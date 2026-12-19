#!/usr/bin/env python3
"""Random small-shape accuracy test for the ConvTranspose2D operator.

Generates shapes inside the Tiny-path window (see TINY_MAC_LIMIT in op_host), runs the NPU binary
once with all of them, and compares every output against an fp32 numpy reference
computed on the same (already rounded) inputs.

Usage: run_random_test.py <path_to_test_npu> [seed] [count]
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

TINY_MAC_LIMIT = 16384


def conv_transpose2d_ref(x, w, b, stride, padding, out_pad, dilation):
    """fp32 reference in the gather form.

    y[n, co, oh, ow] = b[co] + sum_{ci, kh, kw} x[n, ci, ih, iw] * w[ci, co, kh, kw] over the
    positions with ih = (oh + padding - kh * dilation) / stride and iw likewise integral and in range.
    """
    n, c_in, h_in, w_in = x.shape
    _, c_out, k_h, k_w = w.shape
    h_out = (h_in - 1) * stride - 2 * padding + dilation * (k_h - 1) + out_pad + 1
    w_out = (w_in - 1) * stride - 2 * padding + dilation * (k_w - 1) + out_pad + 1
    y = np.zeros((n, c_out, h_out, w_out), dtype=np.float32)
    oh = np.arange(h_out)
    ow = np.arange(w_out)
    for kh in range(k_h):
        ih = oh + padding - kh * dilation
        rows_ok = (ih % stride == 0) & (ih >= 0) & (ih < h_in * stride)
        xr = x[:, :, np.where(rows_ok, ih // stride, 0), :]
        if not rows_ok.all():
            xr = xr * rows_ok[None, None, :, None]
        for kw in range(k_w):
            iw = ow + padding - kw * dilation
            cols_ok = (iw % stride == 0) & (iw >= 0) & (iw < w_in * stride)
            xw = xr[..., np.where(cols_ok, iw // stride, 0)]
            if not cols_ok.all():
                xw = xw * cols_ok[None, None, None, :]
            y += np.einsum("nchw,ck->nkhw", xw, w[:, :, kh, kw], optimize=True)
    if b is not None:
        y += b[None, :, None, None]
    return y


def gen_cases(seed, count):
    rng = np.random.default_rng(seed)
    cases = []
    guard = 0
    while len(cases) < count and guard < count * 500:
        guard += 1
        n = int(rng.integers(1, 4))
        c_in = int(rng.integers(1, 17))
        c_out = int(rng.integers(1, 17))
        h_in = int(rng.integers(1, 21))
        w_in = int(rng.integers(1, 41))
        k_h = int(rng.integers(1, 6))
        k_w = int(rng.integers(1, 6))
        stride = int(rng.integers(1, 4))
        dilation = int(rng.integers(1, 3))
        # padding must leave a positive output size: (h_in - 1) * stride - 2 * padding + ...
        max_pad = ((h_in - 1) * stride + dilation * (k_h - 1)) // 2
        max_pad_w = ((w_in - 1) * stride + dilation * (k_w - 1)) // 2
        padding = int(rng.integers(0, min(max_pad, max_pad_w) + 1))
        out_pad = int(rng.integers(0, stride))
        if n * c_in * h_in * w_in * c_out * k_h * k_w > TINY_MAC_LIMIT:
            continue
        dtype = "fp16" if rng.random() < 0.5 else "fp32"
        has_bias = int(rng.random() < 0.7)
        cases.append((f"r{len(cases):03d}", dtype, has_bias, n, c_in, h_in, w_in, c_out, k_h, k_w,
                      stride, padding, out_pad, dilation, 1))
    return cases


# Hand-picked corners: single channel, 1x1 kernels, no padding, output_padding, dilation 2.
FIXED = [
    ("f_1x1x1x1", "fp32", 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1),
    ("f_1x1x1x1_s2", "fp16", 0, 1, 1, 1, 1, 1, 1, 1, 2, 0, 1, 1, 1),
    ("f_k1x3", "fp32", 1, 1, 3, 4, 8, 2, 1, 3, 1, 1, 0, 1, 1),
    ("f_k3x1", "fp16", 1, 2, 5, 6, 3, 4, 3, 1, 1, 0, 0, 2, 1),
    ("f_padmax", "fp32", 1, 1, 4, 9, 9, 3, 3, 3, 1, 3, 0, 1, 1),
    ("f_s2_w16", "fp16", 1, 1, 2, 8, 8, 16, 3, 3, 2, 1, 1, 1, 1),
    ("f_s3_w16", "fp32", 1, 1, 2, 8, 6, 4, 3, 3, 3, 1, 0, 2, 1),
    ("f_dil2", "fp16", 1, 1, 3, 7, 10, 3, 3, 3, 1, 2, 0, 2, 1),
    ("f_ex1", "fp32", 1, 1, 4, 8, 8, 4, 3, 3, 1, 0, 0, 1, 1),
    ("f_ex1_nobias", "fp16", 0, 1, 4, 8, 8, 4, 3, 3, 1, 0, 0, 1, 1),
    ("f_n3_c1", "fp32", 1, 3, 1, 5, 5, 1, 3, 3, 1, 0, 0, 1, 1),
]


def run_suite(runner_bin: str, seed: int, count: int) -> int:
    rng = np.random.default_rng(seed + 1000)
    cases = FIXED + gen_cases(seed, count)
    with tempfile.TemporaryDirectory(prefix="ct2d_rnd_") as tmpdir:
        tmp = Path(tmpdir)
        case_lines = []
        goldens = {}
        for idx, spec in enumerate(cases):
            (name, dtype, has_bias, n, c_in, h_in, w_in, c_out, k_h, k_w,
             stride, padding, out_pad, dilation, iters) = spec
            np_dt = np.float16 if dtype == "fp16" else np.float32

            x_np = rng.normal(0.0, 1.0, size=(n, c_in, h_in, w_in)).astype(np_dt)
            w_np = rng.normal(0.0, 0.2, size=(c_in, c_out, k_h, k_w)).astype(np_dt)
            b_np = rng.normal(0.0, 0.5, size=(c_out,)).astype(np.float32) if has_bias else None

            y_ref = conv_transpose2d_ref(
                x_np.astype(np.float32), w_np.astype(np.float32),
                b_np if has_bias else None, stride, padding, out_pad, dilation)

            x_path = tmp / f"{idx}_x.bin"
            w_path = tmp / f"{idx}_w.bin"
            b_path = tmp / f"{idx}_b.bin"
            y_path = tmp / f"{idx}_y.bin"
            x_np.tofile(x_path)
            w_np.tofile(w_path)
            if has_bias:
                b_np.tofile(b_path)
            goldens[name] = (y_ref, dtype)

            case_lines.append(
                f"{name} {dtype} {has_bias} {n} {c_in} {h_in} {w_in} "
                f"{c_out} {k_h} {k_w} {stride} {padding} {out_pad} {dilation} "
                f"{iters} {x_path} {w_path} {b_path if has_bias else 'none'} {y_path}"
            )

        cases_txt = tmp / "cases.txt"
        cases_txt.write_text("\n".join(case_lines) + "\n", encoding="utf-8")

        proc = subprocess.run([runner_bin, str(cases_txt)], capture_output=True, text=True)
        if proc.stderr.strip():
            print(proc.stderr[-1500:], file=sys.stderr)
        # The runner stops printing a CASE line for a case whose launch failed, and reports a
        # non-deterministic case only on its CASE line; both are listed with their shapes below.
        reported = {ln.split()[1]: ln for ln in proc.stdout.splitlines() if ln.startswith("CASE ")}

        failed = []
        worst = (0.0, "")
        for idx, spec in enumerate(cases):
            name = spec[0]
            y_ref, dtype = goldens[name]
            np_dt = np.float16 if dtype == "fp16" else np.float32
            tol = 1e-3 if dtype == "fp16" else 1e-4
            shape = spec[1:14]

            if name not in reported:
                failed.append((name, "runner-error", 0, 0.0, shape))
                continue
            if "det=FAIL" in reported[name]:
                failed.append((name, "non-deterministic", 0, 0.0, shape))

            y_npu = np.fromfile(tmp / f"{idx}_y.bin", dtype=np_dt).reshape(y_ref.shape)
            diff = np.abs(y_npu.astype(np.float32) - y_ref.astype(np.float32))
            ref_abs = np.abs(y_ref.astype(np.float32))
            bad = (diff > tol) & (diff > tol * ref_abs)
            n_bad = int(np.count_nonzero(bad))
            if bool(np.any(~np.isfinite(y_npu))):
                n_bad += int(np.count_nonzero(~np.isfinite(y_npu)))
            ratio = float(np.max(diff / np.maximum(ref_abs, 1e-8)))
            if ratio > worst[0]:
                worst = (ratio, name)
            if n_bad:
                failed.append((name, "mismatch", n_bad, float(np.max(diff)), shape))

        print(f"cases={len(cases)} failed={len(failed)} worst_rel={worst[0]:.3g} ({worst[1]})")
        for name, why, n_bad, max_abs, shape in failed[:30]:
            print(f"FAIL {name} [{why}] bad={n_bad} max_abs={max_abs:.3g} "
                  f"dtype,bias,n,ci,h,w,co,kh,kw,s,p,op,dil={shape}")
        return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <path_to_test_npu> [seed] [count]", file=sys.stderr)
        sys.exit(1)
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 150
    sys.exit(run_suite(sys.argv[1], seed, count))
