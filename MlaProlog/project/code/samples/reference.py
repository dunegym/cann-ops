#!/usr/bin/python3
# -*- coding:utf-8 -*-
"""
MlaProlog算子golden实现 (非量化版本)

以 numpy 组合实现的结果为 golden。算子完成 MLA Decoder 前向过程中的
Query、KV Cache、Kr Cache 计算与缓存更新。

参考接口: torch_npu.npu_mla_prolog_v3 (非量化场景 weight_quant_mode=0)

约束:
  - He = 7168, Hcq = 1536, Hckv = 512, Dr = 64, Nkv = 1 (均固定)
  - D ∈ {64, 128, 256} (qk head dim, 泛化)
  - N 为 2 的幂次方 (1/2/4/8/16/32/64/128)
  - 非量化场景 dtype 仅支持 bfloat16
  - cache_mode = PA_BSND
  - rope_sin / rope_cos 为必选位置参数, T>0 时执行 RoPE
  - kv_cache 为 4 维 [BlockNum, BlockSize, Nkv, Hckv]; kr_cache 为 4 维 [BlockNum, BlockSize, Nkv, Dr], 不支持空 tensor

注: 中间计算通过 float32 位运算模拟 bfloat16 舍入，最终输出使用 ml_dtypes.bfloat16。
"""

import numpy as np
import ml_dtypes


# ---------------------------------------------------------------------------
# bfloat16 仿真 (无需 ml_dtypes)
# ---------------------------------------------------------------------------
def _bf16_round(x):
    """将 float32 数组按 round-to-nearest-even 截断到 bfloat16 精度, 返回 float32。

    bfloat16 = float32 的高 16 位 (1位符号 + 8位指数 + 7位尾数)。
    """
    x = np.asarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    bits = bits + rounding_bias
    bf16_bits = (bits >> np.uint32(16)).astype(np.uint32) << np.uint32(16)
    return bf16_bits.view(np.float32)


# ---------------------------------------------------------------------------
# RoPE 辅助 (interleave-half 模式, 与新文档一致)
# ---------------------------------------------------------------------------
def _rotate_half(x):
    """rotate_half: 将最后一维前后两半交换并取负前半。

    配合前置的 reshape+transpose (interleave) 实现新文档的 interleave-half RoPE 模式:
      x_part1 = cat(x[::2], x[1::2])   <- 由 reshape(Dr/2,2).transpose 实现
      x_part2 = cat(-x[1::2], x[::2])  <- 等价于 rotate_half(x_part1)
      y = x_part1 * cos + x_part2 * sin
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate((-x2, x1), axis=-1)


# ---------------------------------------------------------------------------
# 核心实现
# ---------------------------------------------------------------------------
def impl(token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr,
         rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos,
         kv_cache, kr_cache, cache_index,
         cache_mode='PA_BSND',
         rmsnorm_epsilon_cq=1e-5, rmsnorm_epsilon_ckv=1e-5):
    """MlaProlog算子golden实现 (非量化, 参考 torch_npu.npu_mla_prolog_v3)

    参数名与顺序与 JSON 的 input_desc + attr_desc 一致:
        token_x          : (T, He) bfloat16, 输入 token
        weight_dq        : (He, Hcq) bfloat16, Query 下采样权重
        weight_uq_qr     : (Hcq, N*(D+Dr)) bfloat16, Query 上采样+RoPE 权重
        weight_uk        : (N, D, Hckv) bfloat16, Key 上采样权重
        weight_dkv_kr    : (He, Hckv+Dr) bfloat16, Key 下采样+RoPE 权重
        rmsnorm_gamma_cq : (Hcq,) bfloat16, cQ 的 RmsNorm gamma
        rmsnorm_gamma_ckv: (Hckv,) bfloat16, cKV 的 RmsNorm gamma
        rope_sin         : (T, Dr) bfloat16, RoPE sin (必选, T>0 时执行 RoPE)
        rope_cos         : (T, Dr) bfloat16, RoPE cos (必选, T>0 时执行 RoPE)
        kv_cache         : (BlockNum, BlockSize, Nkv, Hckv) bfloat16, KV 缓存 (原地更新, 不支持空)
        kr_cache         : (BlockNum, BlockSize, Nkv, Dr) bfloat16, KR 缓存 (原地更新, 不支持空)
        cache_index      : (T,) int64, PA 模式缓存索引
        cache_mode       : str, 默认 'PA_BSND'
        rmsnorm_epsilon_cq : float, 默认 1e-5
        rmsnorm_epsilon_ckv: float, 默认 1e-5

    返回: (query, query_rope, kv_cache_updated, kr_cache_updated)
        query            : (T, N, Hckv)  bfloat16
        query_rope       : (T, N, Dr)    bfloat16
        kv_cache_updated : 同 kv_cache shape (BlockNum, BlockSize, Nkv, Hckv), bfloat16
        kr_cache_updated : 同 kr_cache shape (BlockNum, BlockSize, Nkv, Dr), bfloat16
    """
    # ---- 统一转 float32 计算 ----
    token_x_f = token_x.astype(np.float32)
    w_dq_f = weight_dq.astype(np.float32)
    w_uq_qr_f = weight_uq_qr.astype(np.float32)
    w_uk_f = weight_uk.astype(np.float32)
    w_dkv_kr_f = weight_dkv_kr.astype(np.float32)
    gamma_cq_f = rmsnorm_gamma_cq.astype(np.float32)
    gamma_ckv_f = rmsnorm_gamma_ckv.astype(np.float32)
    rope_sin_f = rope_sin.astype(np.float32)
    rope_cos_f = rope_cos.astype(np.float32)

    T, He = token_x_f.shape
    Hcq = w_dq_f.shape[1]
    N, D, Hckv = w_uk_f.shape
    Dr = w_uq_qr_f.shape[1] // N - D

    # ---- matmul1: token_x @ W_dq ----
    matmul1_res = token_x_f @ w_dq_f
    matmul1_res = _bf16_round(matmul1_res)

    # ---- rmsnorm1 (cQ) ----
    norm1_res = matmul1_res / np.sqrt(
        np.mean(matmul1_res ** 2, axis=-1, keepdims=True) + rmsnorm_epsilon_cq)
    norm1_res = norm1_res * gamma_cq_f
    norm1_res = _bf16_round(norm1_res)

    # ---- matmul2: norm1_res @ W_uq_qr -> (T, N, D+Dr) ----
    matmul2_res = norm1_res @ w_uq_qr_f
    matmul2_res = _bf16_round(matmul2_res)
    matmul2_res = matmul2_res.reshape(T, N, D + Dr)

    # ---- splitD1 ----
    splitd1_res1 = matmul2_res[:, :, :D]   # q^C 前置 (T, N, D)
    splitd1_res2 = matmul2_res[:, :, D:]   # q^R 前置 (T, N, Dr)

    # ---- matmul3: per-N (N,T,D) @ (N,D,Hckv) -> (T,N,Hckv) ----
    splitd1_t = splitd1_res1.transpose(1, 0, 2)  # (N, T, D)
    # weight_uk 固定为 bfloat16, 始终做 bf16 精度截断
    splitd1_t = _bf16_round(splitd1_t)
    out1_t = np.zeros((N, T, Hckv), dtype=np.float32)
    for n in range(N):
        out1_t[n] = splitd1_t[n] @ w_uk_f[n]
    query = out1_t.transpose(1, 0, 2)  # (T, N, Hckv)

    # ---- rotary1 (query_rope) — interleave-half RoPE ----
    # T>0 且 rope_sin/rope_cos 非空时执行 RoPE
    do_rope = T > 0 and rope_sin_f.size > 0 and rope_cos_f.size > 0
    if do_rope:
        cos = np.broadcast_to(rope_cos_f[:, None, :], (T, N, Dr))
        sin = np.broadcast_to(rope_sin_f[:, None, :], (T, N, Dr))
        q = splitd1_res2.reshape(T, N, Dr // 2, 2).transpose(0, 1, 3, 2).reshape(T, N, Dr)
        query_rope = (q * cos) + (_rotate_half(q) * sin)
    else:
        query_rope = splitd1_res2.copy()

    # ---- matmul4: token_x @ W_dkv_kr -> (T, Hckv+Dr) ----
    matmul4_res = token_x_f @ w_dkv_kr_f
    matmul4_res = _bf16_round(matmul4_res)

    # ---- splitD2 ----
    splitd2_res1 = matmul4_res[:, :Hckv]   # c^{KV} 前置
    splitd2_res2 = matmul4_res[:, Hckv:]   # k^R 前置

    # ---- rotary2 (kR) — interleave-half RoPE, 始终转 bfloat16 ----
    if do_rope:
        k = splitd2_res2.reshape(T, 1, Dr // 2, 2).transpose(0, 1, 3, 2).reshape(T, Dr)
        rotary2_res = (k * rope_cos_f) + (_rotate_half(k) * rope_sin_f)
    else:
        rotary2_res = splitd2_res2.copy()
    rotary2_res = _bf16_round(rotary2_res)

    # ---- rmsnorm2 (cKV) ----
    norm2_res = splitd2_res1 / np.sqrt(
        np.mean(splitd2_res1 ** 2, axis=-1, keepdims=True) + rmsnorm_epsilon_ckv)
    norm2_res = norm2_res * gamma_ckv_f

    # ---- scatter to caches (PA_BSND) ----
    # kv_cache / kr_cache 不支持空 tensor, 直接执行 scatter
    kv_out = kv_cache.astype(np.float32).copy()
    kr_out = kr_cache.astype(np.float32).copy()
    BlockNum, BlockSize, _, _ = kv_out.shape
    kv_r = kv_out.reshape(BlockNum * BlockSize, 1, Hckv)
    kr_r = kr_out.reshape(BlockNum * BlockSize, 1, Dr)
    idx = cache_index.reshape(-1).astype(np.int64)
    for i in range(T):
        kv_r[idx[i], 0, :] = _bf16_round(norm2_res[i])  # 写入时转 bfloat16
        kr_r[idx[i], 0, :] = rotary2_res[i]              # 已是 bfloat16
    kv_out = kv_r.reshape(BlockNum, BlockSize, 1, Hckv)
    kr_out = kr_r.reshape(BlockNum, BlockSize, 1, Dr)

    # ---- 最终 dtype 转换 (非量化场景始终 bfloat16) ----
    query = _bf16_round(query).astype(ml_dtypes.bfloat16)
    query_rope = _bf16_round(query_rope).astype(ml_dtypes.bfloat16)
    kv_out = _bf16_round(kv_out).astype(ml_dtypes.bfloat16)
    kr_out = _bf16_round(kr_out).astype(ml_dtypes.bfloat16)

    return query, query_rope, kv_out, kr_out


# ---------------------------------------------------------------------------
# 测试用例 (与 JSON 15 个 npu_case 对应, 纯 numpy 生成数据)
# ---------------------------------------------------------------------------
def _gen_case(T, N, BlockSize, BlockNum, D=128, seed=0):
    """生成一个测试用例的输入数据并调用 impl, 返回 (query, query_rope, kv, kr)。

    固定维度: He=7168, Hcq=1536, Hckv=512, Dr=64
    D ∈ {64, 128, 256} (qk head dim, 泛化)
    N 必须为 2 的幂次方。
    dtype 始终为 bfloat16 (用 float32 仿真)。
    T>0 时 rope_sin/rope_cos 非空, 执行 RoPE。
    """
    He, Hcq, Hckv, Dr = 7168, 1536, 512, 64
    dt = np.float32  # bfloat16 用 float32 仿真

    rng = np.random.RandomState(seed)
    token_x = rng.uniform(-1.0, 1.0, (T, He)).astype(dt)
    w_dq = rng.uniform(-0.05, 0.05, (He, Hcq)).astype(dt)
    w_uq_qr = rng.uniform(-0.05, 0.05, (Hcq, N * (D + Dr))).astype(dt)
    w_uk = rng.uniform(-0.05, 0.05, (N, D, Hckv)).astype(dt)
    w_dkv_kr = rng.uniform(-0.05, 0.05, (He, Hckv + Dr)).astype(dt)
    gamma_cq = rng.uniform(0.8, 1.2, (Hcq,)).astype(dt)
    gamma_ckv = rng.uniform(0.8, 1.2, (Hckv,)).astype(dt)
    rope_sin = rng.uniform(-1.0, 1.0, (T, Dr)).astype(dt)
    rope_cos = rng.uniform(-1.0, 1.0, (T, Dr)).astype(dt)
    kv_cache = np.zeros((BlockNum, BlockSize, 1, Hckv), dtype=dt)
    kr_cache = np.zeros((BlockNum, BlockSize, 1, Dr), dtype=dt)
    cache_index = np.arange(T, dtype=np.int64)  # 顺序索引

    return impl(token_x, w_dq, w_uq_qr, w_uk, w_dkv_kr,
                gamma_cq, gamma_ckv, rope_sin, rope_cos,
                kv_cache, kr_cache, cache_index, cache_mode='PA_BSND')


if __name__ == "__main__":
    # 公共固定维度: He=7168, Hcq=1536, Hckv=512, Dr=64
    # D ∈ {64, 128, 256} (qk head dim, 泛化)
    # N 必须为 2 的幂次方: 1/2/4/8/16/32/64/128
    # dtype 始终为 bfloat16, cache_mode=PA_BSND
    cases = [
        # (T,    N,   BS,  BN,  D,   desc)
        (7,    1,   16,  1,   64,  "01|不对齐|极小|D=64 - T=7(质数),N=1,D=64"),
        (7,    1,   16,  1,   128, "02|不对齐|极小|D=128 - T=7(质数),N=1,D=128"),
        (8,    1,   16,  1,   256, "03|对齐|极小|D=256 - T=8,N=1,D=256 (2幂)"),
        (16,   2,   32,  1,   64,  "04|对齐|小|D=64 - T=16,N=2,D=64"),
        (48,   2,   16,  3,   128, "05|不对齐|小|D=128 - T=48,N=2 (T非2幂)"),
        (64,   4,   64,  1,   256, "06|对齐|中小|D=256 - T=64,N=4,D=256"),
        (128,  8,   128, 1,   64,  "07|对齐|中|D=64 - T=128,N=8,D=64"),
        (192,  8,   64,  3,   128, "08|不对齐|中|D=128 - T=192,N=8 (T非2幂)"),
        (256,  16,  128, 2,   256, "09|对齐|中大|D=256 - T=256,N=16,D=256"),
        (480,  16,  96,  5,   64,  "10|不对齐|中大|D=64 - T=480,N=16,D=64"),
        (512,  32,  256, 2,   128, "11|对齐|大|D=128 - T=512,N=32"),
        (960,  32,  128, 8,   256, "12|不对齐|大|D=256 - T=960,N=32 (T非2幂)"),
        (1024, 64,  128, 8,   64,  "13|对齐|大|D=64 - T=1024,N=64"),
        (2048, 128, 256, 8,   128, "14|对齐|超大|D=128 - T=2048,N=128"),
        (4096, 128, 256, 16,  256, "15|对齐|最大|D=256 - T=4096,N=128 (压测)"),
    ]

    all_passed = True
    for i, (T, N, BS, BN, D, desc) in enumerate(cases, 1):
        try:
            q, qr, kv, kr = _gen_case(T, N, BS, BN, D=D, seed=i)
            print(f"Case {i:02d} PASS | {desc}")
            print(f"   query       shape={q.shape}  dtype={q.dtype}  "
                  f"range=[{q.min():.4f}, {q.max():.4f}]")
            print(f"   query_rope  shape={qr.shape}  dtype={qr.dtype}  "
                  f"range=[{qr.min():.4f}, {qr.max():.4f}]")
            print(f"   kv_cache    shape={kv.shape}  dtype={kv.dtype}  "
                  f"nonzero={np.count_nonzero(kv)}")
            print(f"   kr_cache    shape={kr.shape}  dtype={kr.dtype}  "
                  f"nonzero={np.count_nonzero(kr)}")
        except Exception as e:
            all_passed = False
            print(f"Case {i:02d} FAIL | {desc}")
            print(f"   ERROR: {e}")
            import traceback
            traceback.print_exc()

    print()
    if all_passed:
        print("All tests passed!")
    else:
        print("Some tests FAILED!")
        raise SystemExit(1)
