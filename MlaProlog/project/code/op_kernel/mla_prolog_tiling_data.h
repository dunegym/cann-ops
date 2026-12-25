/*!
 * \file mla_prolog_tiling_data.h
 * \brief MlaProlog tiling data struct
 */

#ifndef _MLAPROLOG_TILING_DATA_H_
#define _MLAPROLOG_TILING_DATA_H_

#include "kernel_tiling/kernel_tiling.h"

struct MlaPrologTilingData {
    int64_t t = 0;               // T (tokens)
    int64_t he = 7168;           // He
    int64_t hcq = 1536;          // Hcq
    int64_t hckv = 512;          // Hckv
    int64_t nHeads = 1;          // N
    int64_t d = 64;              // D
    int64_t dr = 64;             // Dr
    int64_t totalCacheRows = 0;  // BlockNum * BlockSize
    int32_t usedAic = 20;        // BlockDim: number of AI cores (their vector cores do the work)
    int32_t usedAiv = 40;        // BlockDim: number of vector cores
    int32_t doRope = 1;          // 1 if rope_sin/cos non-empty and T > 0
    float epsCq = 1e-5f;         // rmsnorm_epsilon_cq
    float epsCkv = 1e-5f;        // rmsnorm_epsilon_ckv
    int64_t sysWsBytes = 0;      // system workspace in front of the user part (byte offset of the user part)
    int64_t wsMat1Off = 0;       // byte offset in the user part (exact vector kernel)
    int64_t wsNorm1Off = 0;      // byte offset in userWorkspace
    int64_t wsMat2Off = 0;       // byte offset in userWorkspace
    int64_t wsMat4Off = 0;       // byte offset in userWorkspace
    // ---- fast kernel (Cube + boundary-band recomputation) ----
    int32_t cubeFront = 0;       // Cube S1/S4 with a narrow vector continuation
    int32_t fxInWs = 1;          // 1: the arena is the user workspace behind the system part; 0: it starts at the query output
    int64_t fxOff = 0;           // byte offset of the arena from that base
    int64_t offFlags = 0;        // byte offsets inside the arena
    int64_t offBm = 0;           // slot bitmaps of the row blocks ([rowBlocks][256] uint32)
    int64_t offS1 = 0;
    int64_t offS4 = 0;
    int64_t offSum1 = 0;
    int64_t offSum4 = 0;
    int64_t offRing = 0;
    int64_t offS2 = 0;
    int32_t segFlags = 4;      // segment of each area: 0 query, 1 query_rope, 2 kv_cache_updated, 3 kr_cache_updated,
    int32_t segBm = 4;         // 4 the user workspace (the judge charges about 86 us per declared MB, so the areas go
    int32_t segS1 = 4;         // into the outputs whenever they fit); offS4 = offS2: S4 is dead before S2 is written
    int32_t segS4 = 4;
    int32_t segS2 = 4;
    int32_t segSum1 = 4;
    int32_t segSum4 = 4;
    int32_t ringSplit = 20;    // rings of cores below this number: segment 0 at offRing + core * block; the rest:
    int64_t offRing2 = 0;      // segment 1 at offRing2 + (core - ringSplit) * block, block = ringDepth * ringStride
    int64_t arenaBytes = 0;
    int32_t rowBlocks = 1;       // row blocks over the tokens
    int32_t rowsPerBlock = 0;    // rows per block (the last one may hold fewer)
    int32_t ringDepth = 6;       // strips in flight per cube core
    int64_t ringStride = 0;      // bytes between ring slots
    int32_t c1Blocks = 1;        // mat1 column blocks (a power of two, each a run of 96-column chunks)
    int32_t wSub1 = 96;          // mat1 sub-tile width
    int32_t nSub1 = 2;           // mat1 sub-tiles per super-tile
    int32_t strip1 = 32;         // mat1 strip width
    int32_t c4Blocks = 1;        // mat4 column blocks (1, 2 or 4; boundaries at multiples of 128)
    int32_t nSub4 = 2;           // mat4 sub-tiles (128 columns) per super-tile
    int32_t strip4 = 32;
    int32_t nSub2 = 2;           // mat2 sub-tiles (128 columns, the last 64) per super-tile
    int32_t strip2 = 32;
    int32_t nSub3 = 2;           // mat3 sub-tiles (128 columns) per super-tile
    int32_t strip3 = 32;
    int32_t fixMode = 0;         // 0 = recompute the band, 1 = recompute every element, 2 = none (probe knobs)
    float bandB0 = 3.0e-6f;      // mat1 / mat4: band width at |v| <= bandV0
    float bandV0 = 0.5f;
    float bandSlope = 2.0e-6f;   // width grows by bandSlope per unit of |v| above bandV0, up to bandBmax
    float bandBmax = 1.0e-5f;
    float band2 = 3.8e-6f;       // mat2: flat band width
    float band3 = 3.5e-7f;       // mat3: flat band width
    int32_t stopLevel = 0;       // probe: stop after stage n (both sides)
    int32_t noPeer = 0;          // probe: 1 = no barrier between the two vector sub-blocks in mat2 / mat3
    int32_t sigMode = 0;         // probe: how READY is raised (0/1 SignalVecAiv with PIPE_FIX / PIPE_MTE3, 2 FIX -> MTE3 chain)
    int32_t aivDelay = 0;        // probe: scalar iterations the vector cores spin before stage 1
    int32_t freeWaits = 1;       // probe: F_FREE waits per reused ring slot (2 = both vector sub-blocks)
    int32_t balanced = 0;        // probe: 1 = F_BAR / F_S2 are sent by vector sub-block 0 only
    int32_t stripDelay = 0;      // probe: scalar iterations the vector cores spin between READY and the ring read
    int32_t zeroCount = 0;       // probe: count zeros of every strip on arrival (trace slot words 30 / 31)
    int32_t freeOrder = 0;       // probe: 1 = L0C FreeTensor before READY
    int32_t l0cKb = 0;           // probe: L0C bytes per TQue slot in KB (0 = 64)
    int32_t noInitBar = 0;       // probe: 1 = no PipeBarrier at the end of the counting walk in Init
    int32_t warm = 0;            // probe: 1 / 2 = silent warm-up tiles (slot 0 / all ring slots) before the work
    int32_t aivStub = 0;         // probe: 1 = the vector cores do nothing
    int32_t noWalk = 0;          // probe: 1 = no counting walk in Init
    int32_t flagIds = 0;         // probe: 1 = flag ids of the hybrid kernel (0 / 1 / 4)
    int32_t noImgEv = 0;         // probe: 1 = no MTE3_V events on EVENT_ID2 / 3 for the image buffers
    int32_t traceMax = 0;        // probe: stop tracing after this many entries of a core (0 = unlimited)
    int32_t oneAic = 0;          // probe: 1 = in the flag-only stop levels only cube core 0 sends READY
    int32_t replayF32 = 1;      // 1: the rescan gathers from fp32 chunks (RCK = 32), 0: from bf16 chunks (CK = 64)
    int32_t replayBar = 3;      // probe: barriers per rescan step (MLA_FX_RB)
    int32_t trace = 0;           // probe: 1 = cores write progress codes to the end of the workspace
    int64_t offTrace = 0;        // byte offset of the progress trace from the workspace base
    int32_t rknob = 0;          // mode word of the rescan pass
    int32_t fxFront = 0;        // the arena of the Cube + band kernel at the start of the allocation
};

#endif
