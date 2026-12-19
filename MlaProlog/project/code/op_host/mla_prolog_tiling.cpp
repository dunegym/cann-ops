/*!
 * \file mla_prolog_tiling.cpp
 * \brief MlaProlog 算子 Tiling 实现
 */

#include <algorithm>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/mla_prolog_tiling_data.h"
#include "../op_kernel/mla_prolog_tiling_key.h"

namespace optiling {

using Ops::Base::CeilAlign;
using Ops::Base::CeilDiv;

static ge::graphStatus MlaPrologTilingFunc(gert::TilingContext* context)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    const int64_t aivNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(aivNum <= 0, OP_LOGE(context, "aivNum is invalid"), return ge::GRAPH_FAILED);

    const gert::StorageShape* tokenXStorage = context->GetInputShape(0);   // [T, He]
    const gert::StorageShape* wDqStorage = context->GetInputShape(1);      // [He, Hcq]
    const gert::StorageShape* wUqQrStorage = context->GetInputShape(2);    // [Hcq, N*(D+Dr)]
    const gert::StorageShape* wUkStorage = context->GetInputShape(3);      // [N, D, Hckv]
    const gert::StorageShape* ropeSinStorage = context->GetInputShape(7);  // [T, Dr]
    const gert::StorageShape* kvCacheStorage = context->GetInputShape(9);  // [BlockNum, BlockSize, Nkv, Hckv]
    OP_CHECK_NULL_WITH_CONTEXT(context, tokenXStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, wDqStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, wUqQrStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, wUkStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, ropeSinStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, kvCacheStorage);

    const gert::Shape& xShape = tokenXStorage->GetStorageShape();
    const gert::Shape& wDqShape = wDqStorage->GetStorageShape();
    const gert::Shape& wUqQrShape = wUqQrStorage->GetStorageShape();
    const gert::Shape& wUkShape = wUkStorage->GetStorageShape();
    const gert::Shape& ropeSinShape = ropeSinStorage->GetStorageShape();
    const gert::Shape& kvShape = kvCacheStorage->GetStorageShape();

    const int64_t t = xShape.GetDim(0);
    const int64_t he = xShape.GetDim(1);
    const int64_t hcq = wDqShape.GetDim(1);
    const int64_t nHeads = wUkShape.GetDim(0);
    const int64_t d = wUkShape.GetDim(1);
    const int64_t hckv = wUkShape.GetDim(2);
    const int64_t dr = wUqQrShape.GetDim(1) / nHeads - d;
    const int64_t totalCacheRows = kvShape.GetDim(0) * kvShape.GetDim(1);

    float epsCq = 1e-5f;
    float epsCkv = 1e-5f;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        if (attrs->GetFloat(1) != nullptr) {
            epsCq = *attrs->GetFloat(1);
        }
        if (attrs->GetFloat(2) != nullptr) {
            epsCkv = *attrs->GetFloat(2);
        }
    }

    int32_t doRope = (t > 0 && ropeSinShape.GetShapeSize() > 0) ? 1 : 0;

    MlaPrologTilingData* tiling = context->GetTilingData<MlaPrologTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    *tiling = MlaPrologTilingData{};

    tiling->t = t;
    tiling->he = he;
    tiling->hcq = hcq;
    tiling->hckv = hckv;
    tiling->nHeads = nHeads;
    tiling->d = d;
    tiling->dr = dr;
    tiling->totalCacheRows = totalCacheRows;
    tiling->doRope = doRope;
    tiling->epsCq = epsCq;
    tiling->epsCkv = epsCkv;

    // Both kernels are launched like a cube kernel: one block per AI core.
    const int64_t aicNum = ascendcPlatform.GetCoreNumAic();
    const int64_t usedAic = (aicNum > 0 && aicNum * 2 <= aivNum) ? aicNum : 1;
    tiling->usedAic = static_cast<int32_t>(usedAic);
    tiling->usedAiv = static_cast<int32_t>(usedAic * 2);
    context->SetBlockDim(static_cast<uint32_t>(usedAic));

    // The workspace starts with the system part that the runtime reserves: with less than 16 MiB in front of the user
    // part every store of the kernel into the workspace faults.
    const int64_t sysWsBytes = static_cast<int64_t>(ascendcPlatform.GetLibApiWorkSpaceSize());

    // ---- fast kernel (Cube + boundary-band recomputation) -------------------------------------------
    bool fast = (t > 0) && (t <= 1024) && (totalCacheRows <= 8192) && (he % 64 == 0) && (hcq % 96 == 0) &&
                ((hckv + dr) % 64 == 0) && (d % 64 == 0) && ((d + dr) % 64 == 0) && (hckv % 128 == 0);
    // the exact vector kernel is faster up to T = 64 (judge 2026-12-16: 1.87 ... 3.91 ms for T <= 64 against about
    // 3.7 ... 4.3 ms of this kernel including the workspace charge); from T = 128 on this kernel wins (4.1 ... 7.6 ms
    // against 6.0 ... 18.3 ms)
    const int64_t fxMinT = 96;
    if (t < fxMinT) {
        fast = false;
    }
    if (0 != 0) {
        fast = false;
    }
    if (fast) {
        const int64_t rowsMax = 96;
        const int64_t nR = (t + rowsMax - 1) / rowsMax;
        // a multiple of 8 rows per block: the chunk sums of a tile go to GM as one 32-byte aligned run
        const int64_t rowsPer = ((t + nR - 1) / nR + 7) / 8 * 8;
        const int64_t t8 = (t + 7) / 8 * 8;
        const int64_t mPadMax = ((rowsPer + 15) / 16) * 16;
        int64_t c1Blocks = 1;
        for (int64_t cb = 16; cb >= 1; cb >>= 1) {
            if (nR * cb <= usedAic) {
                c1Blocks = cb;
                break;
            }
        }
        if (c1Blocks > hcq / 96) {
            c1Blocks = hcq / 96;
        }
        int64_t c4Blocks = 1;
        for (int64_t cb = 4; cb >= 1; cb >>= 1) {
            if (nR * cb <= usedAic) {
                c4Blocks = cb;
                break;
            }
        }
        const int64_t l0cElems = 128 * 1024 / 4;
        const int64_t cap1 = l0cElems / (mPadMax * 96);
        int64_t nSub1 = 3 < cap1 ? 3 : cap1;
        const int64_t capWide = l0cElems / (mPadMax * 128);
        const int64_t nSubWide = 2 < capWide ? 2 : capWide;
        const int64_t ringStride = 96 * 32 * 4;
        const int64_t ringDepthWant = 6;   // probe: strips in flight per cube core
        // areas of the fast kernel: S4 (mat4) is dead once norm2 is done and S2 is written afterwards, so they share
        // one area behind a software barrier
        const int64_t cols24 = (hckv + dr) > nHeads * (d + dr) ? (hckv + dr) : nHeads * (d + dr);
        const int64_t szS1 = CeilAlign<int64_t>(t * hcq * 2, 512);
        const int64_t szS24 = CeilAlign<int64_t>(t * cols24 * 2, 512);
        const int64_t szSum1 = CeilAlign<int64_t>((hcq / 96) * t8 * 4, 512);
        const int64_t szSum4 = CeilAlign<int64_t>((hckv / 128) * t8 * 4, 512);
        const int64_t szBm = CeilAlign<int64_t>(nR * 1024, 512);
        const int64_t szFlags = CeilAlign<int64_t>(usedAic * 2 * 32, 512);
        // the outputs as scratch (bytes): 0 query, 1 query_rope, 2 kv_cache_updated, 3 kr_cache_updated
        const int64_t cacheRows = kvShape.GetShapeSize() / hckv;
        const int64_t segSize[4] = {t * nHeads * hckv * 2, t * nHeads * dr * 2, cacheRows * hckv * 2, cacheRows * dr * 2};
        int64_t used[4] = {0, 0, 0, 0};
        // place `bytes` in the first of the segments 0..maxSeg that has room (every area inside one segment)
        auto place = [&used, &segSize](int64_t bytes, int32_t maxSeg, int32_t& segOut, int64_t& offOut) -> bool {
            for (int32_t s = 0; s <= maxSeg; ++s) {
                const int64_t start = CeilAlign<int64_t>(used[s], 512);
                if (start + bytes <= segSize[s]) {
                    segOut = s;
                    offOut = start;
                    used[s] = start + bytes;
                    return true;
                }
            }
            return false;
        };
        // small areas that are dead before the cache outputs are written: query_rope and the cache outputs first
        auto placeSmall = [&used, &segSize](int64_t bytes, int32_t& segOut, int64_t& offOut) -> bool {
            const int32_t order[4] = {1, 3, 2, 0};
            for (int32_t k = 0; k < 4; ++k) {
                const int32_t s = order[k];
                const int64_t start = CeilAlign<int64_t>(used[s], 512);
                if (start + bytes <= segSize[s]) {
                    segOut = s;
                    offOut = start;
                    used[s] = start + bytes;
                    return true;
                }
            }
            return false;
        };
        int32_t segS1 = 4, segS24 = 4, segSum1 = 4, segSum4 = 4, segBm = 4, segFlags = 4;
        int64_t offS1 = 0, offS24 = 0, offSum1 = 0, offSum4 = 0, offBm = 0, offFlags = 0;
        int64_t offRing = 0, offRing2 = 0;
        int32_t ringSplit = static_cast<int32_t>(usedAic);
        int64_t ringDepth = ringDepthWant > 0 ? ringDepthWant : 1;
        // the rings: cores below ringSplit in query at offRing, the others in query_rope at offRing2
        auto layout = [&](int64_t depth) -> bool {
            for (int32_t s = 0; s < 4; ++s) {
                used[s] = 0;
            }
            if (!(place(szS1, 1, segS1, offS1) && place(szS24, 1, segS24, offS24) && place(szSum4, 1, segSum4, offSum4) &&
                  placeSmall(szSum1, segSum1, offSum1) && placeSmall(szBm, segBm, offBm) &&
                  placeSmall(szFlags, segFlags, offFlags))) {
                return false;
            }
            const int64_t block = depth * ringStride;
            const int64_t startQ = CeilAlign<int64_t>(used[0], 512);
            const int64_t startR = CeilAlign<int64_t>(used[1], 512);
            const int64_t inQ = (segSize[0] - startQ) / block;
            const int64_t inR = (segSize[1] - startR) / block;
            if (inQ + inR < usedAic) {
                return false;
            }
            ringSplit = static_cast<int32_t>(inQ < usedAic ? inQ : usedAic);
            offRing = startQ;
            offRing2 = startR;
            ringDepth = depth;
            return true;
        };
        bool zero = false;
        if (1 == 0) {   // default 1 until the areas are localised per row block (the shared
            // areas inside the query output are clobbered by the final writes of other tasks: wrong results 2026-12-18)
            for (int64_t depth = ringDepthWant > 0 ? ringDepthWant : 1; depth >= 1; --depth) {
                if (layout(depth)) {
                    zero = true;
                    break;
                }
            }
        }
        int64_t arenaBytes = 0;
        if (!zero) {
            // the workspace path: every area in a row behind the system part
            int64_t off = 0;
            offFlags = off;
            off += szFlags;
            offBm = off;
            off += szBm;
            offS1 = off;
            off += szS1;
            offS24 = off;
            off += szS24;
            offSum1 = off;
            off += szSum1;
            offSum4 = off;
            off += szSum4;
            offRing = off;
            offRing2 = off;
            off += CeilAlign<int64_t>(usedAic * ringDepth * ringStride, 512);
            arenaBytes = off;
            ringSplit = static_cast<int32_t>(usedAic);
        }
        tiling->fxInWs = static_cast<int32_t>(zero ? 0 : 1);
        tiling->fxOff = 0;   // probe: byte offset of the arena inside the user workspace
        tiling->offFlags = offFlags;
        tiling->segFlags = segFlags;
        tiling->offBm = offBm;
        tiling->segBm = segBm;
        tiling->offS1 = offS1;
        tiling->segS1 = segS1;
        tiling->offS4 = offS24;
        tiling->segS4 = segS24;
        tiling->offS2 = offS24;
        tiling->segS2 = segS24;
        tiling->offSum1 = offSum1;
        tiling->segSum1 = segSum1;
        tiling->offSum4 = offSum4;
        tiling->segSum4 = segSum4;
        tiling->offRing = offRing;
        tiling->offRing2 = offRing2;
        tiling->ringSplit = ringSplit;
        tiling->arenaBytes = arenaBytes;
        tiling->rowBlocks = static_cast<int32_t>(nR);
        tiling->rowsPerBlock = static_cast<int32_t>(rowsPer);
        tiling->ringDepth = static_cast<int32_t>(ringDepth);
        tiling->ringStride = ringStride;
        tiling->c1Blocks = static_cast<int32_t>(c1Blocks);
        tiling->wSub1 = 96;
        tiling->nSub1 = static_cast<int32_t>(nSub1);
        tiling->strip1 = static_cast<int32_t>(32);   // probe: mat1 strip width
        tiling->c4Blocks = static_cast<int32_t>(c4Blocks);
        tiling->nSub4 = static_cast<int32_t>(nSubWide);
        tiling->strip4 = 32;
        tiling->nSub2 = static_cast<int32_t>(nSubWide);
        tiling->strip2 = 32;
        tiling->nSub3 = static_cast<int32_t>(nSubWide);
        tiling->strip3 = 32;
        tiling->fixMode = static_cast<int32_t>(0);
        tiling->stopLevel = static_cast<int32_t>(0);     // probe: stop after stage n
        tiling->noPeer = static_cast<int32_t>(0);      // probe: no barrier between sub-blocks
        tiling->sigMode = static_cast<int32_t>(ringDepth < 4 ? 7 : 6);        // probe: how READY is raised (6 = FreeTensor + PipeBarrier + PIPE_FIX)
        tiling->aivDelay = static_cast<int32_t>(0);      // probe: vector cores spin before stage 1
        tiling->freeWaits = static_cast<int32_t>(1);       // probe: F_FREE waits per slot reuse
        tiling->balanced = static_cast<int32_t>(0);       // probe: balanced flag counts
        tiling->stripDelay = static_cast<int32_t>(0);      // probe: spin after READY
        tiling->zeroCount = static_cast<int32_t>(0);       // probe: count strip zeros
        tiling->freeOrder = static_cast<int32_t>(0);       // probe: FreeTensor before READY
        tiling->l0cKb = static_cast<int32_t>(0);          // probe: L0C slot size (KB)
        tiling->noInitBar = static_cast<int32_t>(0);      // probe: no barrier in the counting walk
        tiling->warm = static_cast<int32_t>(0);          // probe: warm-up tiles
        tiling->aivStub = static_cast<int32_t>(0);        // probe: vector cores idle
        tiling->noWalk = static_cast<int32_t>(0);          // probe: no counting walk
        tiling->flagIds = static_cast<int32_t>(0);        // probe: hybrid flag ids
        tiling->noImgEv = static_cast<int32_t>(0);       // probe: no image MTE3_V events
        tiling->traceMax = static_cast<int32_t>(0);       // probe: trace entries per core
        tiling->replayBar = static_cast<int32_t>(3);      // probe: barriers per rescan step
        tiling->replayF32 = static_cast<int32_t>(1);   // probe: 0 = gather from bf16 chunks
        tiling->oneAic = static_cast<int32_t>(0);        // probe: only cube core 0 sends
        // band of the K = He matmuls: flat 3.0e-6 up to |v| = 0.5, then 2.0e-6 per unit of |v|, capped at 1.0e-5
        // (band study cloud/mla_fx_bandstudy.py on T = 7, 64, 256, 480: |Cube - golden| at most 3.5e-6 below 1,
        // 5.5e-6 in [1, 2), 6.7e-6 in [2, 4); earlier measurements 4.0e-6 below 0.5 and 7.6e-6 above 4; the
        // expected number of unflagged flips per matmul is far below 1 for this width)
        tiling->bandB0 = static_cast<float>(3.0e-6);
        tiling->bandV0 = 0.5f;
        tiling->bandSlope = static_cast<float>(2.0e-6);
        tiling->bandBmax = static_cast<float>(1.0e-5);
        tiling->band2 = static_cast<float>(4.2e-6);      // K = Hcq: measured max 3.3e-6
        double b3 = d <= 64 ? 4.0e-7 : (d <= 128 ? 8.0e-7 : 1.5e-6);        // K = D: maxima 2.4e-7 / 4.8e-7 / 9.5e-7
        tiling->band3 = static_cast<float>(b3);

        size_t* currentWorkspace = context->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
        tiling->trace = static_cast<int32_t>(0);
        if (tiling->fxInWs != 0) {
            // the arena starts at offset 0 of the declared 16 MiB + arena workspace (as in the exact vector kernel):
            // stores at +16 MiB of such an allocation fault on the device (IOVA window granularity, see notes)
            tiling->sysWsBytes = 0;
            // Measured on the device (2026-12-16): the workspace pointer the kernel receives already lies 16 MiB
            // behind the pointer the host allocated (the runtime's system part).  Everything the kernel writes at
            // its own pointer + x shows up for the host at allocation + 16 MiB + x; the first 16 MiB of the
            // allocation are not readable on the host, and the kernel must not go past the declared size.
            currentWorkspace[0] = static_cast<size_t>(sysWsBytes + tiling->fxOff + CeilAlign<int64_t>(tiling->arenaBytes, 512) + 8192);
            tiling->offTrace = CeilAlign<int64_t>(tiling->arenaBytes, 512);   // probe trace: right behind the arena
        } else {
            // a mixed launch needs a workspace pointer: with none (size 0) the kernel faults at its first
            // instruction (507057, "MTE accesses an invalid GM address"); 64 bytes are enough (measured 2026-12-18)
            currentWorkspace[0] = static_cast<size_t>(512);
        }
        context->SetTilingKey(GET_TPL_TILING_KEY(MLAPROLOG_TPL_SCH_MODE_0));
        return ge::GRAPH_SUCCESS;
    }

    // ---- exact vector kernel --------------------------------------------------------------------------
    const int64_t wsMat1Bytes = CeilAlign<int64_t>(t * hcq * 2, 512);
    const int64_t wsNorm1Bytes = CeilAlign<int64_t>(t * hcq * 2, 512);
    const int64_t wsMat2Bytes = CeilAlign<int64_t>(t * nHeads * (d + dr) * 2, 512);
    const int64_t wsMat4Bytes = CeilAlign<int64_t>(t * (hckv + dr) * 2, 512);
    const int64_t flagBytes = CeilAlign<int64_t>(usedAic * 2 * 32, 512);
    // The user part sits at offset 0 of the declared 16 MiB + user workspace.
    tiling->sysWsBytes = 0;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(sysWsBytes + flagBytes + wsMat1Bytes + wsNorm1Bytes + wsMat2Bytes +
                                              wsMat4Bytes);
    tiling->wsMat1Off = flagBytes;
    tiling->wsNorm1Off = flagBytes + wsMat1Bytes;
    tiling->wsMat2Off = flagBytes + wsMat1Bytes + wsNorm1Bytes;
    tiling->wsMat4Off = flagBytes + wsMat1Bytes + wsNorm1Bytes + wsMat2Bytes;
    context->SetTilingKey(GET_TPL_TILING_KEY(MLAPROLOG_TPL_SCH_MODE_1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMlaProlog([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct MlaPrologCompileInfo {};

IMPL_OP_OPTILING(MlaProlog)
    .Tiling(MlaPrologTilingFunc)
    .TilingParse<MlaPrologCompileInfo>(TilingParseForMlaProlog);

} // namespace optiling
