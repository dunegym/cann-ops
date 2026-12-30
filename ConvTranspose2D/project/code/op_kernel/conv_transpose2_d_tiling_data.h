/*!
 * \file conv_transpose2_d_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _CONVTRANSPOSE2D_TILING_DATA_H_
#define _CONVTRANSPOSE2D_TILING_DATA_H_

#include "kernel_tiling/kernel_tiling.h"

struct ConvTranspose2DTilingData {
    int64_t n = 0;
    int64_t cIn = 0;
    int64_t hIn = 0;
    int64_t wIn = 0;
    int64_t cOut = 0;
    int64_t kH = 0;
    int64_t kW = 0;
    int64_t hOut = 0;
    int64_t wOut = 0;
    int64_t stride = 1;
    int64_t padding = 0;
    int64_t outputPadding = 0;
    int64_t dilation = 1;
    int64_t wsSlotElems = 0;
    int64_t totalTiles = 0;
    int64_t coBlocks = 0;
    int64_t ohBlocks = 0;
    int32_t hasBias = 0;
    int32_t usedCoreNum = 1;
    int32_t owTile = 0;
    int32_t qStride = 0;
    int32_t rowsPerCore = 0;
    int32_t extraRows = 0;
    int32_t coTile = 0;
    int32_t ohTile = 0;
    int32_t colBatchSlots = 1;
    int32_t colRowStride = 0;
    int32_t cacheW = 0;
    int32_t cacheB = 0;
    int32_t ohBatch = 1;
    int32_t reserved0 = 0;
    // Tiny path (TilingKey 6/7): how the (n, co) pairs and their accumulator rows are split over cores.
    int32_t tinyTasksPerPair = 1;
    int32_t tinyRowsPerTask = 0;
    int32_t tinyBanks = 1;
    // The same fields and the shape, packed into four 64-bit words so that a core reads them with
    // four loads (layout in op_host/conv_transpose2_d_tiling.cpp, PackTinyArgs).
    int64_t tinyPack[4] = {0, 0, 0, 0};
    AscendC::tiling::TCubeTiling cubeTiling{};
    // Padding to a 32-byte boundary: the kernel copies tinyRows in with one block transfer.
    int32_t tinyPad[2] = {0, 0};
    // Tiny path (TilingKey 6/7), filled by the host when they fit: row 0 of the gather table of every
    // column shift ([shift][column], shiftCount * lr entries), then row 0 of the output-phase offset
    // table of every phase ([phase][column], stride * outRow entries). Their lengths ride in tinyPack[3]
    // (bits 24..31 and 32..40); a length of 0 leaves the table to the kernel.
    int32_t tinyRows[256] = {};
};
#endif
