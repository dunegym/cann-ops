/*!
 * \file mla_prolog.cpp
 * \brief MlaProlog 算子 kernel 入口
 */

#include "lib/matmul_intf.h"      // mixed-type kernels are built with the matmul interface in scope
#include "mla_prolog.h"           // exact vector kernel (tiling key 1)
// the Cube + band kernel (tiling key 0) lives in mla_prolog.h behind the exact vector kernel

extern "C" __global__ __aicore__ void mla_prolog(
    GM_ADDR token_x, GM_ADDR weight_dq, GM_ADDR weight_uq_qr, GM_ADDR weight_uk,
    GM_ADDR weight_dkv_kr, GM_ADDR rmsnorm_gamma_cq, GM_ADDR rmsnorm_gamma_ckv,
    GM_ADDR rope_sin, GM_ADDR rope_cos, GM_ADDR kv_cache, GM_ADDR kr_cache,
    GM_ADDR cache_index, GM_ADDR query, GM_ADDR query_rope,
    GM_ADDR kv_cache_updated, GM_ADDR kr_cache_updated,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MlaPrologTilingData);
    // One block per AI core; its two vector cores do the vector work.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(MlaPrologTilingData, tilingData, tiling);
    if (TILING_KEY_IS(0)) {
        NsMlaPrologFx::MlaPrologFx op;
        op.Init(token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr,
                rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos,
                kv_cache, kr_cache, cache_index, query, query_rope,
                kv_cache_updated, kr_cache_updated, workspace, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        NsMlaProlog::MlaPrologKernel op;
        op.Init(token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr,
                rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos,
                kv_cache, kr_cache, cache_index, query, query_rope,
                kv_cache_updated, kr_cache_updated, workspace, &tilingData);
        op.Process();
    }
}
