/*!
 * \file conv_transpose2_d.h
 * \brief ConvTranspose2D 算子 kernel 类定义
 */

#ifndef CONVTRANSPOSE2D_H
#define CONVTRANSPOSE2D_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include <cstddef>
#if __has_include("lib/matmul_intf.h")
#include "lib/matmul_intf.h"
#else
#include "adv_api/matmul_intf.h"
#endif
#include "conv_transpose2_d_tiling_data.h"
#include "conv_transpose2_d_tiling_key.h"

namespace NsConvTranspose2D {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
// Bytes the runtime keeps in front of the workspace argument it hands to the kernel.
constexpr uint64_t SYS_WS_BYTES = 16ULL * 1024ULL * 1024ULL;
// The area in front of the workspace argument is cleared while the launch starts: nothing may be stored
// there before this many cycles (20 ns each) have passed since the core entered Process (device,
// 2026-12-22: a pattern stored at once kept holes in 17 of 18 launches, after a 10 us wait in none).
constexpr int64_t WS_READY_CYCLES = 750;
constexpr uint8_t CROSS_MODE_BLOCK = 0x2;

__aicore__ inline int64_t FloorDiv(int64_t a, int64_t b)
{
    if (b == 1) {
        return a;
    }
    if (b == 2) {
        return (a >= 0) ? (a >> 1) : -((1 - a) >> 1);
    }
    int64_t q = a / b;
    int64_t r = a % b;
    return (r != 0 && ((r < 0) != (b < 0))) ? (q - 1) : q;
}

__aicore__ inline int64_t CeilDiv(int64_t a, int64_t b)
{
    return FloorDiv(a + b - 1, b);
}

__aicore__ inline int64_t CeilAlign(int64_t a, int64_t align)
{
    return ((a + align - 1) / align) * align;
}

__aicore__ inline bool MapOhKhToIh(
    int64_t ohIdx, int64_t kh, int64_t padding, int64_t dilation, int64_t stride, int64_t hIn, int64_t& ih)
{
    const int64_t th = ohIdx + padding - kh * dilation;
    if (th < 0) {
        return false;
    }
    if (stride == 1) {
        ih = th;
        return ih < hIn;
    }
    if (stride == 2) {
        if ((th & 1) != 0) {
            return false;
        }
        ih = th >> 1;
        return ih < hIn;
    }
    if ((th % stride) != 0) {
        return false;
    }
    ih = th / stride;
    return ih < hIn;
}

__aicore__ inline void BuildKwTable(
    int32_t owTile, int64_t wOut, int64_t wIn, int64_t kW, int64_t padding, int64_t dilation,
    int64_t stride, int32_t qStride, int64_t maxRightPad, int32_t srcUbAlign,
    int16_t* kwIwBegin, int16_t* kwCnt, uint16_t* kwAccOff, uint8_t* kwQRem,
    uint8_t* kwRw, uint16_t* kwQAligned, uint16_t* kwUbStride, uint8_t* kwRightPad,
    uint8_t* kwContig, uint8_t* kwUseDc, bool& kwTableValid)
{
    kwTableValid = false;
    if (owTile < wOut || kW > 16) {
        return;
    }
    const bool wInAligned8 = ((wIn & 7) == 0);
    for (int64_t kw = 0; kw < kW; ++kw) {
        const int64_t colShift = padding - kw * dilation;
        int64_t iwBegin = CeilDiv(colShift, stride);
        if (iwBegin < 0) {
            iwBegin = 0;
        }
        int64_t iwEnd = FloorDiv(wOut - 1 + colShift, stride) + 1;
        if (iwEnd > wIn) {
            iwEnd = wIn;
        }
        if (iwBegin >= iwEnd) {
            kwCnt[kw] = 0;
            kwContig[kw] = 0;
            kwRightPad[kw] = 0;
            kwUbStride[kw] = 0;
            kwUseDc[kw] = 0;
            continue;
        }
        const int64_t cnt = iwEnd - iwBegin;
        const int64_t owLocalBegin = iwBegin * stride - colShift;
        const int64_t rw = owLocalBegin % stride;
        const int64_t qBegin = owLocalBegin / stride;
        const int64_t qRem = qBegin & 7;
        const int64_t qAligned = qBegin - qRem;
        const int64_t padTail = (qAligned == 0) ? (static_cast<int64_t>(qStride) - cnt - qRem) : -1;
        const bool canContig = (padTail >= 0 && padTail <= maxRightPad && ((qStride % srcUbAlign) == 0));
        const uint8_t rightPad = canContig ? static_cast<uint8_t>(padTail) : 0;
        const int64_t ubStride = canContig
            ? static_cast<int64_t>(qStride)
            : CeilAlign(cnt + qRem, static_cast<int64_t>(srcUbAlign));
        const int64_t gmGap = wIn - cnt;
        const bool useDc = wInAligned8 && (qRem == 0) && (rightPad == 0) &&
            ((cnt & 7) == 0) && ((gmGap & 7) == 0) && ((iwBegin & 7) == 0);

        kwIwBegin[kw] = static_cast<int16_t>(iwBegin);
        kwCnt[kw] = static_cast<int16_t>(cnt);
        kwAccOff[kw] = static_cast<uint16_t>(rw * qStride + qAligned);
        kwQRem[kw] = static_cast<uint8_t>(qRem);
        kwRw[kw] = static_cast<uint8_t>(rw);
        kwQAligned[kw] = static_cast<uint16_t>(qAligned);
        kwUbStride[kw] = static_cast<uint16_t>(ubStride);
        kwRightPad[kw] = rightPad;
        kwContig[kw] = canContig ? 1 : 0;
        kwUseDc[kw] = useDc ? 1 : 0;
    }
    kwTableValid = true;
}

struct RowTaskMeta {
    uint16_t accOff[256];
    uint16_t cnt[256];
    uint8_t qRem[256];
    uint8_t rw[256];
    int32_t numTasks = 0;
};

struct MultiRowTaskMeta {
    uint32_t srcRelOff[256];
    uint16_t ubBaseBlock[256];
    uint16_t accDstStart[256];
    uint16_t ubRowStride[256];
    uint16_t vecCount[256];
    uint16_t cnt[256];
    uint8_t qRem[256];
    uint8_t rightPad[256];
    uint8_t useDc[256];
    uint8_t bucketId[256];
    uint8_t contigAdd[256];
    uint8_t mRows[256];
    uint8_t addOrder[256];
    int32_t numTasks = 0;
};

__aicore__ inline void InitGatherOffBuf(
    TBuf<QuePosition::VECCALC>& gatherOffBuf,
    int32_t owTile, int64_t outRowStride, int64_t stride, int64_t maxQh, int32_t qStride, int32_t ohBatch = 1)
{
    const int64_t rowStepBytes = maxQh * static_cast<int64_t>(qStride) * static_cast<int64_t>(sizeof(float));
    const int64_t pPeriod = stride * 8;
    LocalTensor<int32_t> gInt = gatherOffBuf.Get<int32_t>();
    // Columns at or beyond owTile are never emitted; with ohBatch > 1 the row pitch is the padded
    // output width, which can be narrower than owTile, so those columns are zeroed instead of
    // running the pattern into the next row.
    const int32_t rowElems = (owTile < outRowStride) ? owTile : static_cast<int32_t>(outRowStride);
    if (outRowStride <= 64 || outRowStride <= pPeriod || stride > 16) {
        int64_t r = 0;
        int64_t q = 0;
        for (int32_t ow = 0; ow < rowElems; ++ow) {
            gInt.SetValue(ow, static_cast<int32_t>(r * rowStepBytes + q * static_cast<int64_t>(sizeof(float))));
            if (++r == stride) {
                r = 0;
                ++q;
            }
        }
        for (int32_t ow = rowElems; ow < static_cast<int32_t>(outRowStride); ++ow) {
            gInt.SetValue(ow, 0);
        }
        PipeBarrier<PIPE_ALL>();
    } else {
        int64_t r = 0;
        int64_t q = 0;
        for (int32_t ow = 0; ow < static_cast<int32_t>(pPeriod); ++ow) {
            gInt.SetValue(ow, static_cast<int32_t>(r * rowStepBytes + q * static_cast<int64_t>(sizeof(float))));
            if (++r == stride) {
                r = 0;
                ++q;
            }
        }
        PipeBarrier<PIPE_ALL>();
        int64_t filled = pPeriod;
        while (filled < outRowStride) {
            const int64_t rem = outRowStride - filled;
            const int64_t chunk = (rem < filled) ? rem : filled;
            const int32_t byteDelta = static_cast<int32_t>((filled / stride) * static_cast<int64_t>(sizeof(float)));
            Adds(gInt[filled], gInt[0], byteDelta, static_cast<int32_t>(chunk));
            PipeBarrier<PIPE_V>();
            filled += chunk;
        }
        for (int32_t ow = rowElems; ow < static_cast<int32_t>(outRowStride); ++ow) {
            gInt.SetValue(ow, 0);
        }
        PipeBarrier<PIPE_ALL>();
    }
    if (ohBatch > 1) {
        const int64_t qhRowStepBytes = static_cast<int64_t>(qStride) * static_cast<int64_t>(sizeof(float));
        const int64_t phStepBytes = stride * rowStepBytes;
        int64_t ph = 1;
        int64_t qh = 0;
        if (ph == stride) {
            ph = 0;
            qh = 1;
        }
        for (int32_t b = 1; b < ohBatch; ++b) {
            const int32_t rowDeltaBytes = static_cast<int32_t>(ph * phStepBytes + qh * qhRowStepBytes);
            Adds(gInt[static_cast<int64_t>(b) * outRowStride], gInt[0], rowDeltaBytes, static_cast<int32_t>(outRowStride));
            if (++ph == stride) {
                ph = 0;
                ++qh;
            }
        }
        PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline int64_t CalcMultiBatchLen(
    int64_t rPos, int64_t rowFinish, int64_t ohPos, int64_t ohCnt, int32_t ohBatch)
{
    int64_t len = ohCnt - ohPos;
    if (rowFinish - rPos < len) {
        len = rowFinish - rPos;
    }
    if (static_cast<int64_t>(ohBatch) < len) {
        len = static_cast<int64_t>(ohBatch);
    }
    return len;
}

template <typename T>
__aicore__ inline void EmitMultiRowOutputImpl(
    TQue<QuePosition::VECOUT, BUFFER_NUM>& outputQueueY,
    TBuf<QuePosition::VECCALC>& yFloatBuf,
    TBuf<QuePosition::VECCALC>& gatherOffBuf,
    GlobalTensor<T>& yGm,
    LocalTensor<float>& accLocal,
    int64_t yBatchStride, int64_t yChannelStride, int64_t wOut,
    int64_t stride, int32_t qStride, int32_t ohBatch,
    int64_t nIdx, int64_t coIdx, int64_t ohBStart,
    int64_t curBatch, int64_t owStart, int64_t curOwLen)
{
    const int64_t rowAccStride = stride * qStride;
    const int64_t outRowStride = CeilAlign(curOwLen, (sizeof(T) == 2) ? 16 : 8);
    LocalTensor<T> outLocal = outputQueueY.AllocTensor<T>();

    if (stride == 1) {
        if (curBatch > 1 && rowAccStride == outRowStride) {
            if constexpr (sizeof(T) == 2) {
                Cast(outLocal, accLocal, RoundMode::CAST_RINT, static_cast<int32_t>(curBatch * outRowStride));
            } else {
                DataCopy(outLocal, accLocal, static_cast<uint32_t>(curBatch * outRowStride));
            }
        } else {
            if constexpr (sizeof(T) == 2) {
                for (int64_t b = 0; b < curBatch; ++b) {
                    Cast(
                        outLocal[b * outRowStride], accLocal[b * rowAccStride],
                        RoundMode::CAST_RINT, static_cast<int32_t>(curOwLen));
                }
            } else {
                for (int64_t b = 0; b < curBatch; ++b) {
                    DataCopy(
                        outLocal[b * outRowStride], accLocal[b * rowAccStride],
                        static_cast<uint32_t>(outRowStride));
                }
            }
        }
    } else {
        LocalTensor<uint32_t> gatherOff = gatherOffBuf.Get<uint32_t>();
        const bool use2dGather = (ohBatch > 1) && (curBatch > 1) && (curOwLen == wOut);
        if constexpr (sizeof(T) == 2) {
            LocalTensor<float> yFloat = yFloatBuf.Get<float>();
            if (use2dGather) {
                Gather(yFloat, accLocal, gatherOff, 0U, static_cast<uint32_t>(curBatch * outRowStride));
                PipeBarrier<PIPE_V>();
                Cast(outLocal, yFloat, RoundMode::CAST_RINT, static_cast<int32_t>(curBatch * outRowStride));
            } else {
                const int64_t maxQh = (ohBatch > 1) ? CeilDiv(static_cast<int64_t>(ohBatch), stride) : 1;
                int64_t ph = 0;
                int64_t qh = 0;
                for (int64_t b = 0; b < curBatch; ++b) {
                    const int64_t accRowBase = (ph * stride * maxQh + qh) * qStride;
                    Gather(yFloat, accLocal[accRowBase], gatherOff, 0U, static_cast<uint32_t>(curOwLen));
                    PipeBarrier<PIPE_V>();
                    Cast(outLocal[b * outRowStride], yFloat, RoundMode::CAST_RINT, static_cast<int32_t>(curOwLen));
                    if (b + 1 < curBatch) {
                        PipeBarrier<PIPE_V>();
                    }
                    if (++ph == stride) {
                        ph = 0;
                        ++qh;
                    }
                }
            }
        } else {
            if (use2dGather) {
                Gather(outLocal, accLocal, gatherOff, 0U, static_cast<uint32_t>(curBatch * outRowStride));
            } else {
                const int64_t maxQh = (ohBatch > 1) ? CeilDiv(static_cast<int64_t>(ohBatch), stride) : 1;
                int64_t ph = 0;
                int64_t qh = 0;
                for (int64_t b = 0; b < curBatch; ++b) {
                    const int64_t accRowBase = (ph * stride * maxQh + qh) * qStride;
                    Gather(outLocal[b * outRowStride], accLocal[accRowBase], gatherOff, 0U, static_cast<uint32_t>(curOwLen));
                    if (++ph == stride) {
                        ph = 0;
                        ++qh;
                    }
                }
            }
        }
    }
    outputQueueY.EnQue(outLocal);

    LocalTensor<T> outReady = outputQueueY.DeQue<T>();
    const int64_t yOffset = nIdx * yBatchStride + coIdx * yChannelStride + ohBStart * wOut + owStart;
    if (((curOwLen * static_cast<int64_t>(sizeof(T))) & 31) == 0 &&
        ((yOffset * static_cast<int64_t>(sizeof(T))) & 31) == 0) {
        DataCopy(yGm[yOffset], outReady, static_cast<uint32_t>(curBatch * curOwLen));
    } else {
        DataCopyExtParams copyOutParams{
            static_cast<uint16_t>(curBatch),
            static_cast<uint32_t>(curOwLen * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
        DataCopyPad(yGm[yOffset], outReady, copyOutParams);
    }
    outputQueueY.FreeTensor(outReady);
}

template <typename T>
class ConvTranspose2D {
public:
    __aicore__ inline ConvTranspose2D() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, const ConvTranspose2DTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void IssueInputChunk(
        int64_t xOffset, int32_t curCiCnt, int64_t cnt, int64_t qRem, uint32_t srcGapBytes, uint8_t rightPad = 0);
    __aicore__ inline void ConsumeMultiRowInput(
        LocalTensor<float>& accLocal, int32_t prevM, int64_t prevDstStart,
        int32_t prevVecCount, int64_t prevUbStride, uint8_t prevContig, float prevWVal);
    __aicore__ inline void LoadXKwCache(int64_t nIdx);
    __aicore__ inline void ProcessMultiRow(
        int64_t nIdx, int64_t coIdx, int64_t ohBStart, int64_t curBatch, float biasVal);
    __aicore__ inline void ProcessRowTile(
        int64_t nIdx, int64_t coIdx, int64_t ohIdx, int64_t owStart, int64_t curOwLen, float biasVal);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY_;
    TBuf<QuePosition::VECCALC> accBuf_;
    TBuf<QuePosition::VECCALC> xFloatBuf_;
    TBuf<QuePosition::VECCALC> yFloatBuf_;
    TBuf<QuePosition::VECCALC> gatherOffBuf_;
    TBuf<QuePosition::VECCALC> wCacheBuf_;
    TBuf<QuePosition::VECCALC> bCacheBuf_;
    TBuf<QuePosition::VECCALC> xKwCacheBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> wGm_;
    GlobalTensor<float> bGm_;
    GlobalTensor<T> yGm_;

    int64_t n_ = 0;
    int64_t cIn_ = 0;
    int64_t hIn_ = 0;
    int64_t wIn_ = 0;
    int64_t cOut_ = 0;
    int64_t kH_ = 0;
    int64_t kW_ = 0;
    int64_t hOut_ = 0;
    int64_t wOut_ = 0;
    int64_t stride_ = 1;
    int64_t padding_ = 0;
    int64_t dilation_ = 1;
    int32_t hasBias_ = 0;
    int32_t owTile_ = 0;
    int32_t qStride_ = 0;
    int32_t cacheW_ = 0;
    int32_t cacheB_ = 0;
    int32_t ciBatch_ = 1;
    int32_t ohBatch_ = 1;
    int32_t xKwRowStride_ = 0;
    int64_t maxQh_ = 1;
    int32_t accBanks_ = 1;
    bool cacheSyncPending_ = false;

    int64_t cachedNIdx_ = -1;
    int64_t rowStart_ = 0;
    int64_t rowEnd_ = 0;
    int64_t xChannelStride_ = 0;
    int64_t xBatchStride_ = 0;
    int64_t wCinStride_ = 0;
    int64_t wCoutStride_ = 0;
    int64_t yChannelStride_ = 0;
    int64_t yBatchStride_ = 0;
    int16_t kwIwBegin_[16] = {};
    int16_t kwCnt_[16] = {};
    uint16_t kwAccOff_[16] = {};
    uint8_t kwQRem_[16] = {};
    uint8_t kwRw_[16] = {};
    uint16_t kwQAligned_[16] = {};
    uint16_t kwUbStride_[16] = {};
    uint8_t kwRightPad_[16] = {};
    uint8_t kwContig_[16] = {};
    uint8_t kwUseDc_[16] = {};
    bool kwTableValid_ = false;
};

template <typename T>
__aicore__ inline void ConvTranspose2D<T>::Init(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, const ConvTranspose2DTilingData* tilingData)
{
    n_ = tilingData->n;
    cIn_ = tilingData->cIn;
    hIn_ = tilingData->hIn;
    wIn_ = tilingData->wIn;
    cOut_ = tilingData->cOut;
    kH_ = tilingData->kH;
    kW_ = tilingData->kW;
    hOut_ = tilingData->hOut;
    wOut_ = tilingData->wOut;
    stride_ = tilingData->stride;
    padding_ = tilingData->padding;
    dilation_ = tilingData->dilation;
    hasBias_ = tilingData->hasBias;
    owTile_ = tilingData->owTile;
    qStride_ = tilingData->qStride;
    cacheW_ = tilingData->cacheW;
    cacheB_ = (hasBias_ != 0) ? tilingData->cacheB : 0;
    ciBatch_ = (tilingData->colBatchSlots > 0) ? tilingData->colBatchSlots : 1;
    ohBatch_ = (tilingData->ohBatch > 0) ? tilingData->ohBatch : 1;
    xKwRowStride_ = (cacheW_ != 0) ? tilingData->colRowStride : 0;
    maxQh_ = (ohBatch_ > 1) ? CeilDiv(static_cast<int64_t>(ohBatch_), stride_) : 1;
    accBanks_ = (ohBatch_ > 1 && xKwRowStride_ > 0 && tilingData->reserved0 == 4) ? 4 : 1;
    cacheSyncPending_ = false;
    cachedNIdx_ = -1;

    const int64_t coreIdx = static_cast<int64_t>(GetBlockIdx());
    const int64_t rowsPerCore = static_cast<int64_t>(tilingData->rowsPerCore);
    const int64_t extraRows = static_cast<int64_t>(tilingData->extraRows);
    if (coreIdx < extraRows) {
        rowStart_ = coreIdx * (rowsPerCore + 1);
        rowEnd_ = rowStart_ + rowsPerCore + 1;
    } else {
        rowStart_ = extraRows * (rowsPerCore + 1) + (coreIdx - extraRows) * rowsPerCore;
        rowEnd_ = rowStart_ + rowsPerCore;
    }

    xChannelStride_ = hIn_ * wIn_;
    xBatchStride_ = cIn_ * xChannelStride_;
    wCoutStride_ = kH_ * kW_;
    wCinStride_ = cOut_ * wCoutStride_;
    yChannelStride_ = hOut_ * wOut_;
    yBatchStride_ = cOut_ * yChannelStride_;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), static_cast<uint64_t>(n_ * xBatchStride_));
    wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(w), static_cast<uint64_t>(cIn_ * wCinStride_));
    if (hasBias_ != 0) {
        bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b), static_cast<uint64_t>(cOut_));
    }
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), static_cast<uint64_t>(n_ * yBatchStride_));

    const int64_t qW = CeilDiv(static_cast<int64_t>(owTile_), stride_);
    const int64_t xInElems = CeilAlign(qW + 16, 16);
    const int64_t owAligned16 = CeilAlign(static_cast<int64_t>(owTile_), 16);
    const int64_t owAligned8 = CeilAlign(static_cast<int64_t>(owTile_), 8);

    if (ohBatch_ > 1 && xKwRowStride_ > 0) {
        const int64_t xKwStageElems = cIn_ * hIn_ * static_cast<int64_t>(xKwRowStride_);
        pipe_.InitBuffer(inputQueueX_, BUFFER_NUM, static_cast<uint32_t>(xKwStageElems * sizeof(T)));
        pipe_.InitBuffer(
            outputQueueY_, BUFFER_NUM,
            static_cast<uint32_t>(static_cast<int64_t>(ohBatch_) * owAligned16 * sizeof(T)));
        pipe_.InitBuffer(
            accBuf_,
            static_cast<uint32_t>(static_cast<int64_t>(accBanks_) * stride_ * stride_ * maxQh_ * qStride_ * sizeof(float)));
        pipe_.InitBuffer(xKwCacheBuf_, static_cast<uint32_t>(kW_ * xKwStageElems * sizeof(float)));
        if constexpr (sizeof(T) == 2) {
            if (stride_ > 1) {
                pipe_.InitBuffer(
                    yFloatBuf_,
                    static_cast<uint32_t>(static_cast<int64_t>(ohBatch_) * owAligned16 * sizeof(float)));
            }
        }
    } else if (ohBatch_ > 1) {
        const int64_t maxM = CeilDiv(static_cast<int64_t>(ohBatch_), stride_);
        pipe_.InitBuffer(inputQueueX_, BUFFER_NUM, static_cast<uint32_t>(maxM * xInElems * sizeof(T)));
        pipe_.InitBuffer(
            outputQueueY_, BUFFER_NUM,
            static_cast<uint32_t>(static_cast<int64_t>(ohBatch_) * owAligned16 * sizeof(T)));
        pipe_.InitBuffer(
            accBuf_,
            static_cast<uint32_t>(stride_ * stride_ * maxQh_ * qStride_ * sizeof(float)));
        if constexpr (sizeof(T) == 2) {
            pipe_.InitBuffer(xFloatBuf_, static_cast<uint32_t>(maxM * xInElems * sizeof(float)));
            if (stride_ > 1) {
                pipe_.InitBuffer(
                    yFloatBuf_,
                    static_cast<uint32_t>(static_cast<int64_t>(ohBatch_) * owAligned16 * sizeof(float)));
            }
        }
    } else {
        pipe_.InitBuffer(inputQueueX_, BUFFER_NUM, static_cast<uint32_t>(static_cast<int64_t>(ciBatch_) * xInElems * sizeof(T)));
        pipe_.InitBuffer(outputQueueY_, BUFFER_NUM, static_cast<uint32_t>(owAligned16 * sizeof(T)));
        pipe_.InitBuffer(accBuf_, static_cast<uint32_t>(stride_ * qStride_ * sizeof(float)));

        if constexpr (sizeof(T) == 2) {
            const int64_t xFloatElems = (ciBatch_ > 1)
                ? (static_cast<int64_t>(ciBatch_) * xInElems)
                : CeilAlign(qW + 8, 8);
            pipe_.InitBuffer(xFloatBuf_, static_cast<uint32_t>(xFloatElems * sizeof(float)));
            if (stride_ > 1) {
                pipe_.InitBuffer(yFloatBuf_, static_cast<uint32_t>(owAligned8 * sizeof(float)));
            }
        }
    }
    if (stride_ > 1) {
        const int64_t gatherRowStride = (sizeof(T) == 2) ? owAligned16 : owAligned8;
        const int64_t gatherElems = (ohBatch_ > 1)
            ? (static_cast<int64_t>(ohBatch_) * gatherRowStride)
            : owAligned8;
        pipe_.InitBuffer(gatherOffBuf_, static_cast<uint32_t>(gatherElems * sizeof(uint32_t)));
        if (rowStart_ < rowEnd_) {
            InitGatherOffBuf(
                gatherOffBuf_, owTile_,
                // The multi-row output gathers with the padded wOut as row pitch, not padded owTile.
                (ohBatch_ > 1) ? CeilAlign(wOut_, (sizeof(T) == 2) ? 16 : 8) : owAligned8,
                stride_, maxQh_, qStride_, ohBatch_);
        }
    }
    if (cacheB_ != 0) {
        pipe_.InitBuffer(bCacheBuf_, static_cast<uint32_t>(CeilAlign(cOut_, 8) * sizeof(float)));
        if (rowStart_ < rowEnd_) {
            LocalTensor<float> bCacheLocal = bCacheBuf_.Get<float>();
            DataCopyExtParams copyBParams{1, static_cast<uint32_t>(cOut_ * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
            DataCopyPadExtParams<float> padBParams{false, 0, 0, 0.0f};
            DataCopyPad(bCacheLocal, bGm_, copyBParams, padBParams);
        }
    }
    if (cacheW_ != 0) {
        const int64_t wElems = cIn_ * wCinStride_;
        pipe_.InitBuffer(wCacheBuf_, static_cast<uint32_t>(CeilAlign(wElems * static_cast<int64_t>(sizeof(T)), 32)));
        if (rowStart_ < rowEnd_) {
            LocalTensor<T> wCacheLocal = wCacheBuf_.Get<T>();
            DataCopyExtParams copyWParams{1, static_cast<uint32_t>(wElems * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
            DataCopyPadExtParams<T> padWParams{false, 0, 0, static_cast<T>(0)};
            DataCopyPad(wCacheLocal, wGm_, copyWParams, padWParams);
        }
    }
    if (rowStart_ < rowEnd_ && (cacheB_ != 0 || cacheW_ != 0)) {
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        cacheSyncPending_ = true;
    }
    constexpr int64_t maxRightPadT = (sizeof(T) == 2) ? 15 : 7;
    constexpr int32_t srcUbAlignT = (sizeof(T) == 2) ? 16 : 8;
    if (rowStart_ < rowEnd_) {
        BuildKwTable(
            owTile_, wOut_, wIn_, kW_, padding_, dilation_, stride_, qStride_,
            maxRightPadT, srcUbAlignT,
            kwIwBegin_, kwCnt_, kwAccOff_, kwQRem_,
            kwRw_, kwQAligned_, kwUbStride_, kwRightPad_, kwContig_, kwUseDc_, kwTableValid_);
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2D<T>::IssueInputChunk(
    int64_t xOffset, int32_t curCiCnt, int64_t cnt, int64_t qRem, uint32_t srcGapBytes, uint8_t rightPad)
{
    DataCopyExtParams copyInParams{
        static_cast<uint16_t>(curCiCnt),
        static_cast<uint32_t>(cnt * static_cast<int64_t>(sizeof(T))),
        srcGapBytes, 0, 0};
    DataCopyPadExtParams<T> padInParams{
        (qRem > 0) || (rightPad > 0), static_cast<uint8_t>(qRem), rightPad, static_cast<T>(0)};
    LocalTensor<T> xInLocal = inputQueueX_.AllocTensor<T>();
    DataCopyPad(xInLocal, xGm_[xOffset], copyInParams, padInParams);
    inputQueueX_.EnQue(xInLocal);
}

__aicore__ inline void ApplyMultiRowAxpy(
    LocalTensor<float>& accLocal, LocalTensor<float>& xSrc,
    int64_t qStride, int32_t prevM, int64_t prevDstStart,
    int32_t prevVecCount, int64_t prevUbStride, uint8_t prevContig, float prevWVal)
{
    if (prevContig != 0 && prevM > 1) {
        Axpy(accLocal[prevDstStart], xSrc[0], prevWVal, prevM * static_cast<int32_t>(qStride));
    } else {
        for (int32_t j = 0; j < prevM; ++j) {
            Axpy(
                accLocal[prevDstStart + static_cast<int64_t>(j) * qStride],
                xSrc[static_cast<int64_t>(j) * prevUbStride], prevWVal, prevVecCount);
        }
    }
    PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void ConvTranspose2D<T>::ConsumeMultiRowInput(
    LocalTensor<float>& accLocal, int32_t prevM, int64_t prevDstStart,
    int32_t prevVecCount, int64_t prevUbStride, uint8_t prevContig, float prevWVal)
{
    LocalTensor<T> xReady = inputQueueX_.DeQue<T>();
    if constexpr (sizeof(T) == 2) {
        LocalTensor<float> xFloat = xFloatBuf_.Get<float>();
        Cast(xFloat, xReady, RoundMode::CAST_NONE, static_cast<int32_t>(static_cast<int64_t>(prevM) * prevUbStride));
        PipeBarrier<PIPE_V>();
        ApplyMultiRowAxpy(
            accLocal, xFloat, qStride_, prevM, prevDstStart,
            prevVecCount, prevUbStride, prevContig, prevWVal);
    } else {
        ApplyMultiRowAxpy(
            accLocal, xReady, qStride_, prevM, prevDstStart,
            prevVecCount, prevUbStride, prevContig, prevWVal);
    }
    inputQueueX_.FreeTensor(xReady);
}

template <typename T>
__aicore__ inline void ConvTranspose2D<T>::LoadXKwCache(int64_t nIdx)
{
    const int64_t totalInRows = cIn_ * hIn_;
    const int64_t xKwStageElems = totalInRows * static_cast<int64_t>(xKwRowStride_);
    LocalTensor<float> xKwCacheLocal = xKwCacheBuf_.Get<float>();
    const int64_t xBatchBase = nIdx * xBatchStride_;

    int64_t curKw = 0;
    while (curKw < kW_ && kwCnt_[curKw] <= 0) {
        ++curKw;
    }
    if (curKw < kW_) {
        const int64_t cnt0 = kwCnt_[curKw];
        const uint32_t srcGap0 = static_cast<uint32_t>((wIn_ - cnt0) * static_cast<int64_t>(sizeof(T)));
        IssueInputChunk(
            xBatchBase + kwIwBegin_[curKw], static_cast<int32_t>(totalInRows),
            cnt0, kwQRem_[curKw], srcGap0, kwRightPad_[curKw]);
    }
    while (curKw < kW_) {
        int64_t nxtKw = curKw + 1;
        while (nxtKw < kW_ && kwCnt_[nxtKw] <= 0) {
            ++nxtKw;
        }
        if (nxtKw < kW_) {
            const int64_t nxtCnt = kwCnt_[nxtKw];
            const uint32_t nxtGap = static_cast<uint32_t>((wIn_ - nxtCnt) * static_cast<int64_t>(sizeof(T)));
            IssueInputChunk(
                xBatchBase + kwIwBegin_[nxtKw], static_cast<int32_t>(totalInRows),
                nxtCnt, kwQRem_[nxtKw], nxtGap, kwRightPad_[nxtKw]);
        }

        const int64_t ubRowStride = static_cast<int64_t>(kwUbStride_[curKw]);
        LocalTensor<T> xReady = inputQueueX_.DeQue<T>();
        const int64_t kwBase = curKw * xKwStageElems;
        if constexpr (sizeof(T) == 2) {
            Cast(
                xKwCacheLocal[kwBase], xReady, RoundMode::CAST_NONE,
                static_cast<int32_t>(totalInRows * ubRowStride));
        } else {
            DataCopy(xKwCacheLocal[kwBase], xReady, static_cast<uint32_t>(totalInRows * ubRowStride));
        }
        PipeBarrier<PIPE_V>();
        inputQueueX_.FreeTensor(xReady);
        curKw = nxtKw;
    }
    cachedNIdx_ = nIdx;
}

template <typename T>
__aicore__ inline void ConvTranspose2D<T>::ProcessMultiRow(
    int64_t nIdx, int64_t coIdx, int64_t ohBStart, int64_t curBatch, float biasVal)
{
    LocalTensor<float> accLocal = accBuf_.Get<float>();
    const int64_t accElems = (stride_ == 1)
        ? (curBatch * static_cast<int64_t>(qStride_))
        : (stride_ * stride_ * maxQh_ * static_cast<int64_t>(qStride_));

    if (xKwRowStride_ > 0) {
        if (nIdx != cachedNIdx_) {
            LoadXKwCache(nIdx);
        }
        LocalTensor<float> xKwCacheLocal = xKwCacheBuf_.Get<float>();
        LocalTensor<T> wCacheLocal = wCacheBuf_.Get<T>();
        const int64_t totalInRows = cIn_ * hIn_;
        const int64_t xKwStageElems = totalInRows * static_cast<int64_t>(xKwRowStride_);
        const int64_t wCoBase = coIdx * wCoutStride_;

        const bool multiBank = (accBanks_ == 4);
        const int32_t numBanks = multiBank ? 4 : 1;
        Duplicate(accLocal, biasVal, static_cast<int32_t>(accElems));
        if (multiBank) {
            Duplicate(accLocal[accElems], 0.0f, static_cast<int32_t>(3 * accElems));
        }
        PipeBarrier<PIPE_V>();

        int32_t bankIdx = 0;
        for (int64_t kh = 0; kh < kH_; ++kh) {
            const int64_t rowShift = padding_ - kh * dilation_;
            int64_t ihFirst = CeilDiv(ohBStart + rowShift, stride_);
            if (ihFirst < 0) {
                ihFirst = 0;
            }
            int64_t ihLast = FloorDiv(ohBStart + curBatch - 1 + rowShift, stride_) + 1;
            if (ihLast > hIn_) {
                ihLast = hIn_;
            }
            if (ihFirst >= ihLast) {
                continue;
            }
            const int64_t m = ihLast - ihFirst;
            const int64_t ohFirstLocal = (ihFirst * stride_ - rowShift) - ohBStart;
            const int64_t ph = ohFirstLocal % stride_;
            const int64_t qhStart = ohFirstLocal / stride_;
            const int64_t wKhBase = wCoBase + kh * kW_;

            for (int64_t kw = 0; kw < kW_; ++kw) {
                const int64_t cnt = kwCnt_[kw];
                if (cnt <= 0) {
                    continue;
                }
                const int64_t rw = static_cast<int64_t>(kwRw_[kw]);
                const int64_t qAligned = static_cast<int64_t>(kwQAligned_[kw]);
                const int64_t accDstStart = ((ph * stride_ + rw) * maxQh_ + qhStart) * qStride_ + qAligned;
                const int32_t vecCount = static_cast<int32_t>(cnt + static_cast<int64_t>(kwQRem_[kw]));
                const int64_t ubRowStride = static_cast<int64_t>(kwUbStride_[kw]);
                const uint8_t contig = kwContig_[kw];
                const int64_t kwBase = kw * xKwStageElems;
                const int64_t wKwBase = wKhBase + kw;

                for (int64_t ci = 0; ci < cIn_; ++ci) {
                    const float wVal = static_cast<float>(wCacheLocal.GetValue(ci * wCinStride_ + wKwBase));
                    const int64_t xBase = kwBase + (ci * hIn_ + ihFirst) * ubRowStride;
                    const int64_t bankOff = multiBank
                        ? (static_cast<int64_t>(bankIdx) * accElems + accDstStart)
                        : accDstStart;
                    if (contig != 0 && m > 1) {
                        Axpy(accLocal[bankOff], xKwCacheLocal[xBase], wVal, static_cast<int32_t>(m * qStride_));
                    } else {
                        for (int64_t j = 0; j < m; ++j) {
                            Axpy(
                                accLocal[bankOff + j * qStride_],
                                xKwCacheLocal[xBase + j * ubRowStride], wVal, vecCount);
                        }
                    }
                    if (++bankIdx == numBanks) {
                        bankIdx = 0;
                        PipeBarrier<PIPE_V>();
                    }
                }
            }
        }
        if (multiBank) {
            if (bankIdx != 0) {
                PipeBarrier<PIPE_V>();
            }
            Add(accLocal[0], accLocal[0], accLocal[accElems], static_cast<int32_t>(accElems));
            Add(accLocal[2 * accElems], accLocal[2 * accElems], accLocal[3 * accElems], static_cast<int32_t>(accElems));
            PipeBarrier<PIPE_V>();
            Add(accLocal[0], accLocal[0], accLocal[2 * accElems], static_cast<int32_t>(accElems));
            PipeBarrier<PIPE_V>();
        }

        EmitMultiRowOutputImpl(
            outputQueueY_, yFloatBuf_, gatherOffBuf_, yGm_, accLocal,
            yBatchStride_, yChannelStride_, wOut_, stride_, qStride_, ohBatch_,
            nIdx, coIdx, ohBStart, curBatch, 0, wOut_);
        return;
    }

    Duplicate(accLocal, biasVal, static_cast<int32_t>(accElems));
    PipeBarrier<PIPE_V>();

    bool hasPrev = false;
    int32_t prevM = 0;
    int64_t prevDstStart = 0;
    int32_t prevVecCount = 0;
    int64_t prevUbStride = 0;
    uint8_t prevContig = 0;
    float prevWVal = 0.0f;

    const int64_t xBatchBase = nIdx * xBatchStride_;
    const int64_t wCoBase = coIdx * wCoutStride_;

    for (int64_t kh = 0; kh < kH_; ++kh) {
        const int64_t rowShift = padding_ - kh * dilation_;
        int64_t ihFirst = CeilDiv(ohBStart + rowShift, stride_);
        if (ihFirst < 0) {
            ihFirst = 0;
        }
        int64_t ihLast = FloorDiv(ohBStart + curBatch - 1 + rowShift, stride_) + 1;
        if (ihLast > hIn_) {
            ihLast = hIn_;
        }
        if (ihFirst >= ihLast) {
            continue;
        }
        const int64_t m = ihLast - ihFirst;
        const int64_t ohFirstLocal = (ihFirst * stride_ - rowShift) - ohBStart;
        const int64_t ph = ohFirstLocal % stride_;
        const int64_t qhStart = ohFirstLocal / stride_;
        const int64_t wKhBase = wCoBase + kh * kW_;

        for (int64_t kw = 0; kw < kW_; ++kw) {
            const int64_t cnt = kwCnt_[kw];
            if (cnt <= 0) {
                continue;
            }
            const int64_t iwBegin = kwIwBegin_[kw];
            const int64_t qRem = kwQRem_[kw];
            const int64_t rw = static_cast<int64_t>(kwRw_[kw]);
            const int64_t qAligned = static_cast<int64_t>(kwQAligned_[kw]);
            const int64_t accDstStart = ((ph * stride_ + rw) * maxQh_ + qhStart) * qStride_ + qAligned;
            const int64_t vecCount = cnt + qRem;
            const uint8_t rightPad = kwRightPad_[kw];
            const int64_t ubRowStride = static_cast<int64_t>(kwUbStride_[kw]);
            const uint8_t contig = kwContig_[kw];
            const uint32_t srcGapBytes = static_cast<uint32_t>((wIn_ - cnt) * static_cast<int64_t>(sizeof(T)));
            const int64_t wKwBase = wKhBase + kw;

            for (int64_t ci = 0; ci < cIn_; ++ci) {
                IssueInputChunk(
                    xBatchBase + ci * xChannelStride_ + ihFirst * wIn_ + iwBegin,
                    static_cast<int32_t>(m), cnt, qRem, srcGapBytes, rightPad);
                if (hasPrev) {
                    ConsumeMultiRowInput(
                        accLocal, prevM, prevDstStart, prevVecCount, prevUbStride, prevContig, prevWVal);
                }
                prevM = static_cast<int32_t>(m);
                prevDstStart = accDstStart;
                prevVecCount = static_cast<int32_t>(vecCount);
                prevUbStride = ubRowStride;
                prevContig = contig;
                prevWVal = (cacheW_ != 0)
                    ? static_cast<float>(wCacheBuf_.Get<T>().GetValue(ci * wCinStride_ + wKwBase))
                    : static_cast<float>(wGm_.GetValue(ci * wCinStride_ + wKwBase));
                hasPrev = true;
            }
        }
    }

    if (hasPrev) {
        ConsumeMultiRowInput(accLocal, prevM, prevDstStart, prevVecCount, prevUbStride, prevContig, prevWVal);
    }

    EmitMultiRowOutputImpl(
        outputQueueY_, yFloatBuf_, gatherOffBuf_, yGm_, accLocal,
        yBatchStride_, yChannelStride_, wOut_, stride_, qStride_, ohBatch_,
        nIdx, coIdx, ohBStart, curBatch, 0, wOut_);
}

template <typename T>
__aicore__ inline void ConvTranspose2D<T>::ProcessRowTile(
    int64_t nIdx, int64_t coIdx, int64_t ohIdx, int64_t owStart, int64_t curOwLen, float biasVal)
{
    LocalTensor<float> accLocal = accBuf_.Get<float>();
    Duplicate(accLocal, biasVal, static_cast<int32_t>(stride_ * qStride_));
    PipeBarrier<PIPE_V>();

    const bool useKwTable = kwTableValid_ && (owStart == 0) && (curOwLen == wOut_);
    const int64_t owEnd = owStart + curOwLen;
    const int64_t xBatchBase = nIdx * xBatchStride_;
    const int64_t wCoBase = coIdx * wCoutStride_;

    for (int64_t kh = 0; kh < kH_; ++kh) {
        int64_t ih = 0;
        if (!MapOhKhToIh(ohIdx, kh, padding_, dilation_, stride_, hIn_, ih)) {
            continue;
        }
        const int64_t xRowBase = xBatchBase + ih * wIn_;
        const int64_t wKhBase = wCoBase + kh * kW_;

        for (int64_t kw = 0; kw < kW_; ++kw) {
            int64_t iwBegin = 0;
            int64_t cnt = 0;
            int64_t qRem = 0;
            int64_t accOffset = 0;
            if (useKwTable) {
                cnt = kwCnt_[kw];
                if (cnt <= 0) {
                    continue;
                }
                iwBegin = kwIwBegin_[kw];
                qRem = kwQRem_[kw];
                accOffset = kwAccOff_[kw];
            } else {
                const int64_t colShift = padding_ - kw * dilation_;
                iwBegin = CeilDiv(owStart + colShift, stride_);
                if (iwBegin < 0) {
                    iwBegin = 0;
                }
                int64_t iwEnd = FloorDiv(owEnd - 1 + colShift, stride_) + 1;
                if (iwEnd > wIn_) {
                    iwEnd = wIn_;
                }
                if (iwBegin >= iwEnd) {
                    continue;
                }
                cnt = iwEnd - iwBegin;
                const int64_t owLocalBegin = (iwBegin * stride_ - colShift) - owStart;
                const int64_t rw = owLocalBegin % stride_;
                const int64_t qBegin = owLocalBegin / stride_;
                qRem = qBegin & 7;
                const int64_t qAligned = qBegin - qRem;
                accOffset = rw * qStride_ + qAligned;
            }
            const int32_t vecCount = static_cast<int32_t>(cnt + qRem);
            const int64_t wKwBase = wKhBase + kw;
            const int64_t ubRowStride = CeilAlign(cnt + qRem, (sizeof(T) == 2) ? 16 : 8);
            const int32_t batchCi = (ciBatch_ > 0) ? ciBatch_ : 1;
            const int32_t numCiChunks = static_cast<int32_t>((cIn_ + batchCi - 1) / batchCi);
            const uint32_t srcGapBytes = static_cast<uint32_t>((xChannelStride_ - cnt) * static_cast<int64_t>(sizeof(T)));

            const int32_t firstCiCnt = (cIn_ > batchCi) ? batchCi : static_cast<int32_t>(cIn_);
            IssueInputChunk(xRowBase + iwBegin, firstCiCnt, cnt, qRem, srcGapBytes);
            for (int32_t c = 0; c < numCiChunks; ++c) {
                const int64_t ciStart = static_cast<int64_t>(c) * batchCi;
                const int64_t remCi = cIn_ - ciStart;
                const int32_t curCiCnt = (remCi > batchCi) ? batchCi : static_cast<int32_t>(remCi);
                if (c + 1 < numCiChunks) {
                    const int64_t nxtStart = ciStart + batchCi;
                    const int64_t nxtRem = cIn_ - nxtStart;
                    const int32_t nxtCnt = (nxtRem > batchCi) ? batchCi : static_cast<int32_t>(nxtRem);
                    IssueInputChunk(xRowBase + nxtStart * xChannelStride_ + iwBegin, nxtCnt, cnt, qRem, srcGapBytes);
                }

                LocalTensor<T> xReady = inputQueueX_.DeQue<T>();
                if constexpr (sizeof(T) == 2) {
                    LocalTensor<float> xFloat = xFloatBuf_.Get<float>();
                    Cast(xFloat, xReady, RoundMode::CAST_NONE, static_cast<int32_t>(curCiCnt * ubRowStride));
                    PipeBarrier<PIPE_V>();
                    for (int32_t j = 0; j < curCiCnt; ++j) {
                        const int64_t ci = ciStart + j;
                        const float wVal = (cacheW_ != 0)
                            ? static_cast<float>(wCacheBuf_.Get<T>().GetValue(ci * wCinStride_ + wKwBase))
                            : static_cast<float>(wGm_.GetValue(ci * wCinStride_ + wKwBase));
                        Axpy(accLocal[accOffset], xFloat[static_cast<int64_t>(j) * ubRowStride], wVal, vecCount);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    for (int32_t j = 0; j < curCiCnt; ++j) {
                        const int64_t ci = ciStart + j;
                        const float wVal = (cacheW_ != 0)
                            ? static_cast<float>(wCacheBuf_.Get<T>().GetValue(ci * wCinStride_ + wKwBase))
                            : static_cast<float>(wGm_.GetValue(ci * wCinStride_ + wKwBase));
                        Axpy(accLocal[accOffset], xReady[static_cast<int64_t>(j) * ubRowStride], wVal, vecCount);
                        PipeBarrier<PIPE_V>();
                    }
                }
                inputQueueX_.FreeTensor(xReady);
            }
        }
    }

    EmitMultiRowOutputImpl(
        outputQueueY_, yFloatBuf_, gatherOffBuf_, yGm_, accLocal,
        yBatchStride_, yChannelStride_, wOut_, stride_, qStride_, 1,
        nIdx, coIdx, ohIdx, 1, owStart, curOwLen);
}

template <typename T>
__aicore__ inline void ConvTranspose2D<T>::Process()
{
    if (rowStart_ >= rowEnd_) {
        return;
    }
    const int64_t rowsPerBatch = cOut_ * hOut_;
    int64_t lastCo = -1;
    float biasVal = 0.0f;

    if (ohBatch_ > 1 && owTile_ >= wOut_ && kwTableValid_) {
        if (xKwRowStride_ > 0) {
            LoadXKwCache(rowStart_ / rowsPerBatch);
        }
        if (cacheSyncPending_) {
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            cacheSyncPending_ = false;
        }
        for (int64_t row = rowStart_; row < rowEnd_;) {
            const int64_t nIdx = row / rowsPerBatch;
            const int64_t rem = row % rowsPerBatch;
            const int64_t coIdx = rem / hOut_;
            const int64_t ohIdx = rem % hOut_;
            const int64_t curBatch = CalcMultiBatchLen(row, rowEnd_, ohIdx, hOut_, ohBatch_);
            if (coIdx != lastCo) {
                if (hasBias_ != 0) {
                    biasVal = (cacheB_ != 0) ? bCacheBuf_.Get<float>().GetValue(coIdx) : bGm_.GetValue(coIdx);
                } else {
                    biasVal = 0.0f;
                }
                lastCo = coIdx;
            }
            ProcessMultiRow(nIdx, coIdx, ohIdx, curBatch, biasVal);
            row += curBatch;
        }
        return;
    }

    if (cacheSyncPending_) {
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        cacheSyncPending_ = false;
    }
    for (int64_t row = rowStart_; row < rowEnd_; ++row) {
        const int64_t nIdx = row / rowsPerBatch;
        const int64_t rem = row % rowsPerBatch;
        const int64_t coIdx = rem / hOut_;
        const int64_t ohIdx = rem % hOut_;
        if (coIdx != lastCo) {
            if (hasBias_ != 0) {
                biasVal = (cacheB_ != 0) ? bCacheBuf_.Get<float>().GetValue(coIdx) : bGm_.GetValue(coIdx);
            } else {
                biasVal = 0.0f;
            }
            lastCo = coIdx;
        }
        for (int64_t owStart = 0; owStart < wOut_; owStart += owTile_) {
            int64_t curOwLen = wOut_ - owStart;
            if (curOwLen > owTile_) {
                curOwLen = owTile_;
            }
            ProcessRowTile(nIdx, coIdx, ohIdx, owStart, curOwLen, biasVal);
        }
    }
}

template <typename T>
class ConvTranspose2DCube {
public:
    __aicore__ inline ConvTranspose2DCube() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace, const ConvTranspose2DTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void DecodeTile(
        int64_t tileIdx, int64_t& nIdx, int64_t& coStart, int64_t& coCnt,
        int64_t& ohStart, int64_t& ohCnt, int64_t& ihStart, int64_t& ihEnd);
    __aicore__ inline void ProcessAic();
    __aicore__ inline void ProcessAiv();
    __aicore__ inline void IssueColBatch(
        const GlobalTensor<float>& wsSlotGm, int32_t bStart, int32_t bEnd,
        const uint32_t* taskWsOff, const uint16_t* taskCnt, const uint8_t* taskQRem);
    __aicore__ inline void IssueFastAivRow(
        const GlobalTensor<float>& wsSlotGm, int64_t coLocal, int64_t ohIdx,
        int64_t ihStart, int64_t ihEnd, int64_t nAct, RowTaskMeta& meta);
    __aicore__ inline void IssueMultiRowBatch(
        const GlobalTensor<float>& wsSlotGm, int64_t coLocal, int64_t ohBStart, int64_t curBatch,
        int64_t ihStart, int64_t ihEnd, int64_t nAct, MultiRowTaskMeta& meta);
    __aicore__ inline void BuildMultiRowBatchMeta(
        int64_t ohBStart, int64_t curBatch, int64_t ihStart, int64_t ihEnd, int64_t nAct, MultiRowTaskMeta& meta);
    __aicore__ inline void IssueMultiRowFromMeta(
        const GlobalTensor<float>& wsSlotGm, int64_t wsCoBase, const MultiRowTaskMeta& meta);
    __aicore__ inline void EmitMultiRowOutput(
        LocalTensor<float>& accLocal, int64_t nIdx, int64_t coIdx, int64_t ohBStart,
        int64_t curBatch, int64_t owStart, int64_t curOwLen);
    __aicore__ inline void ProcessAivRowTile(
        const GlobalTensor<float>& wsSlotGm, int64_t nIdx, int64_t coIdx, int64_t coLocal,
        int64_t ohIdx, int64_t ihStart, int64_t ihEnd, int64_t nAct,
        int64_t owStart, int64_t curOwLen, float biasVal);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> colQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY_;
    TBuf<QuePosition::VECCALC> accBuf_;
    TBuf<QuePosition::VECCALC> yFloatBuf_;
    TBuf<QuePosition::VECCALC> gatherOffBuf_;
    TBuf<QuePosition::VECCALC> biasBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> wGm_;
    GlobalTensor<float> bGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> wsGm_;

    const ConvTranspose2DTilingData* tilingData_ = nullptr;

    int64_t n_ = 0;
    int64_t cIn_ = 0;
    int64_t hIn_ = 0;
    int64_t wIn_ = 0;
    int64_t cOut_ = 0;
    int64_t kH_ = 0;
    int64_t kW_ = 0;
    int64_t hOut_ = 0;
    int64_t wOut_ = 0;
    int64_t stride_ = 1;
    int64_t padding_ = 0;
    int64_t dilation_ = 1;
    int64_t wsSlotElems_ = 0;
    int64_t totalTiles_ = 0;
    int64_t coBlocks_ = 0;
    int64_t ohBlocks_ = 0;
    int32_t hasBias_ = 0;
    int32_t usedCoreNum_ = 1;
    int32_t owTile_ = 0;
    int32_t qStride_ = 0;
    int32_t coTile_ = 0;
    int32_t ohTile_ = 0;
    int32_t colBatchSlots_ = 1;
    int32_t colRowStride_ = 0;
    int32_t ohBatch_ = 1;
    int64_t maxQh_ = 1;

    int64_t aicId_ = 0;
    int64_t subId_ = 0;
    int64_t tileBegin_ = 0;
    int64_t tileEnd_ = 0;
    int64_t coSplitAlign_ = 1;
    int64_t xBatchStride_ = 0;
    int64_t wCoutStride_ = 0;
    int64_t yChannelStride_ = 0;
    int64_t yBatchStride_ = 0;
    int16_t kwIwBegin_[16] = {};
    int16_t kwCnt_[16] = {};
    uint16_t kwAccOff_[16] = {};
    uint8_t kwQRem_[16] = {};
    uint8_t kwRw_[16] = {};
    uint16_t kwQAligned_[16] = {};
    uint16_t kwUbStride_[16] = {};
    uint8_t kwRightPad_[16] = {};
    uint8_t kwContig_[16] = {};
    uint8_t kwUseDc_[16] = {};
    bool kwTableValid_ = false;
};

template <typename T>
__aicore__ inline void ConvTranspose2DCube<T>::Init(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace, const ConvTranspose2DTilingData* tilingData)
{
    tilingData_ = tilingData;
    n_ = tilingData->n;
    cIn_ = tilingData->cIn;
    hIn_ = tilingData->hIn;
    wIn_ = tilingData->wIn;
    cOut_ = tilingData->cOut;
    kH_ = tilingData->kH;
    kW_ = tilingData->kW;
    hOut_ = tilingData->hOut;
    wOut_ = tilingData->wOut;
    stride_ = tilingData->stride;
    padding_ = tilingData->padding;
    dilation_ = tilingData->dilation;
    wsSlotElems_ = tilingData->wsSlotElems;
    totalTiles_ = tilingData->totalTiles;
    coBlocks_ = tilingData->coBlocks;
    ohBlocks_ = tilingData->ohBlocks;
    hasBias_ = tilingData->hasBias;
    usedCoreNum_ = tilingData->usedCoreNum;
    owTile_ = tilingData->owTile;
    qStride_ = tilingData->qStride;
    coTile_ = tilingData->coTile;
    ohTile_ = tilingData->ohTile;
    colBatchSlots_ = (tilingData->colBatchSlots > 0) ? tilingData->colBatchSlots : 1;
    ohBatch_ = (tilingData->ohBatch > 0) ? tilingData->ohBatch : 1;
    maxQh_ = (ohBatch_ > 1) ? CeilDiv(static_cast<int64_t>(ohBatch_), stride_) : 1;
    const int64_t qW = CeilDiv(static_cast<int64_t>(owTile_), stride_);
    colRowStride_ = (tilingData->colRowStride > 0) ? tilingData->colRowStride : static_cast<int32_t>(CeilAlign(qW + 7, 8));

    xBatchStride_ = cIn_ * hIn_ * wIn_;
    wCoutStride_ = kH_ * kW_;
    yChannelStride_ = hOut_ * wOut_;
    yBatchStride_ = cOut_ * yChannelStride_;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), static_cast<uint64_t>(n_ * xBatchStride_));
    wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(w), static_cast<uint64_t>(cIn_ * cOut_ * wCoutStride_));
    if (hasBias_ != 0) {
        bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b), static_cast<uint64_t>(cOut_));
    }
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), static_cast<uint64_t>(n_ * yBatchStride_));
    GM_ADDR userWorkspace = workspace - SYS_WS_BYTES;
    wsGm_.SetGlobalBuffer(
        reinterpret_cast<__gm__ float*>(userWorkspace),
        static_cast<uint64_t>(usedCoreNum_) * 2ULL * static_cast<uint64_t>(wsSlotElems_));

    if ASCEND_IS_AIC {
        aicId_ = static_cast<int64_t>(GetBlockIdx());
        subId_ = 0;
    }
    if ASCEND_IS_AIV {
        aicId_ = static_cast<int64_t>(GetBlockIdx()) / 2;
        subId_ = static_cast<int64_t>(GetSubBlockIdx());
    }
    if (aicId_ < usedCoreNum_) {
        const int64_t tilesPerAic = totalTiles_ / usedCoreNum_;
        const int64_t remTiles = totalTiles_ % usedCoreNum_;
        tileBegin_ = aicId_ * tilesPerAic + (aicId_ < remTiles ? aicId_ : remTiles);
        tileEnd_ = tileBegin_ + tilesPerAic + (aicId_ < remTiles ? 1 : 0);
    }
    {
        int64_t a = 32 / static_cast<int64_t>(sizeof(T));
        int64_t b = yChannelStride_;
        while (b != 0) {
            const int64_t r = a % b;
            a = b;
            b = r;
        }
        coSplitAlign_ = (32 / static_cast<int64_t>(sizeof(T))) / ((a > 0) ? a : 1);
    }
    if ASCEND_IS_AIV {
        const int64_t owAligned16 = CeilAlign(static_cast<int64_t>(owTile_), 16);
        const int64_t owAligned8 = CeilAlign(static_cast<int64_t>(owTile_), 8);

        pipe_.InitBuffer(
            colQueue_, BUFFER_NUM,
            static_cast<uint32_t>(static_cast<int64_t>(colBatchSlots_) * static_cast<int64_t>(colRowStride_) * sizeof(float)));
        pipe_.InitBuffer(
            outputQueueY_, BUFFER_NUM,
            static_cast<uint32_t>(static_cast<int64_t>(ohBatch_) * owAligned16 * sizeof(T)));
        const int64_t accBufElems = (ohBatch_ > 1)
            ? (stride_ * stride_ * maxQh_ * qStride_)
            : (stride_ * qStride_);
        pipe_.InitBuffer(accBuf_, static_cast<uint32_t>(accBufElems * sizeof(float)));
        if (hasBias_ != 0) {
            pipe_.InitBuffer(biasBuf_, static_cast<uint32_t>(CeilAlign(static_cast<int64_t>(coTile_), 8) * sizeof(float)));
        }

        if (stride_ > 1) {
            if constexpr (sizeof(T) == 2) {
                const int64_t yFloatElems = (ohBatch_ > 1)
                    ? (static_cast<int64_t>(ohBatch_) * owAligned16)
                    : owAligned8;
                pipe_.InitBuffer(yFloatBuf_, static_cast<uint32_t>(yFloatElems * sizeof(float)));
            }
            const int64_t gatherRowStride = (sizeof(T) == 2) ? owAligned16 : owAligned8;
            const int64_t gatherElems = (ohBatch_ > 1)
                ? (static_cast<int64_t>(ohBatch_) * gatherRowStride)
                : owAligned8;
            pipe_.InitBuffer(gatherOffBuf_, static_cast<uint32_t>(gatherElems * sizeof(uint32_t)));
            InitGatherOffBuf(
                gatherOffBuf_, owTile_,
                // The multi-row output gathers with the padded wOut as row pitch, not padded owTile.
                (ohBatch_ > 1) ? CeilAlign(wOut_, (sizeof(T) == 2) ? 16 : 8) : owAligned8,
                stride_, maxQh_, qStride_, ohBatch_);
        }
        BuildKwTable(
            owTile_, wOut_, wIn_, kW_, padding_, dilation_, stride_, qStride_,
            7, 8,
            kwIwBegin_, kwCnt_, kwAccOff_, kwQRem_,
            kwRw_, kwQAligned_, kwUbStride_, kwRightPad_, kwContig_, kwUseDc_, kwTableValid_);
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DCube<T>::DecodeTile(
    int64_t tileIdx, int64_t& nIdx, int64_t& coStart, int64_t& coCnt,
    int64_t& ohStart, int64_t& ohCnt, int64_t& ihStart, int64_t& ihEnd)
{
    const int64_t tilesPerBatch = coBlocks_ * ohBlocks_;
    nIdx = tileIdx / tilesPerBatch;
    const int64_t rem = tileIdx % tilesPerBatch;
    const int64_t coBlk = rem / ohBlocks_;
    const int64_t ohBlk = rem % ohBlocks_;

    coStart = coBlk * static_cast<int64_t>(coTile_);
    coCnt = cOut_ - coStart;
    if (coCnt > coTile_) {
        coCnt = coTile_;
    }

    ohStart = ohBlk * static_cast<int64_t>(ohTile_);
    ohCnt = hOut_ - ohStart;
    if (ohCnt > ohTile_) {
        ohCnt = ohTile_;
    }
    const int64_t ohEnd = ohStart + ohCnt;

    ihStart = CeilDiv(ohStart + padding_ - (kH_ - 1) * dilation_, stride_);
    if (ihStart < 0) {
        ihStart = 0;
    }
    ihEnd = FloorDiv(ohEnd - 1 + padding_, stride_) + 1;
    if (ihEnd > hIn_) {
        ihEnd = hIn_;
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DCube<T>::ProcessAic()
{
    constexpr uint16_t FLAG_READY[2] = {0, 1};
    constexpr uint16_t FLAG_DONE[2] = {2, 3};

    using AType = MatmulType<TPosition::GM, CubeFormat::ND, T, true>;
    using BType = MatmulType<TPosition::GM, CubeFormat::ND, T, false>;
    using CType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
    using BiasType = MatmulType<TPosition::GM, CubeFormat::ND, float>;

    MatmulImpl<AType, BType, CType, BiasType, CFG_MDL> mm;
    mm.Init(&tilingData_->cubeTiling, &pipe_);
    if constexpr (sizeof(T) == 4) {
        mm.SetHF32(false, 0);
    }

    const int64_t orgM = cOut_ * wCoutStride_;
    const int64_t orgN = hIn_ * wIn_;

    int64_t iter = 0;
    for (int64_t tileIdx = tileBegin_; tileIdx < tileEnd_; ++tileIdx, ++iter) {
        const int32_t slot = static_cast<int32_t>(iter & 1);
        if (iter >= 2) {
            CrossCoreWaitFlag(FLAG_DONE[slot]);
        }

        int64_t nIdx = 0;
        int64_t coStart = 0;
        int64_t coCnt = 0;
        int64_t ohStart = 0;
        int64_t ohCnt = 0;
        int64_t ihStart = 0;
        int64_t ihEnd = 0;
        DecodeTile(tileIdx, nIdx, coStart, coCnt, ohStart, ohCnt, ihStart, ihEnd);

        if (ihEnd > ihStart) {
            const int64_t mAct = coCnt * wCoutStride_;
            const int64_t nAct = (ihEnd - ihStart) * wIn_;
            const int64_t wsOffset = (aicId_ * 2 + slot) * wsSlotElems_;
            mm.SetOrgShape(
                static_cast<int>(orgM), static_cast<int>(orgN),
                static_cast<int>(cIn_), static_cast<int>(cIn_), static_cast<int>(nAct));
            mm.SetSingleShape(static_cast<int>(mAct), static_cast<int>(nAct), static_cast<int>(cIn_));
            mm.SetTensorA(wGm_[coStart * wCoutStride_], true);
            mm.SetTensorB(xGm_[nIdx * xBatchStride_ + ihStart * wIn_], false);
            mm.IterateAll(wsGm_[wsOffset]);
        }

        CrossCoreSetFlag<CROSS_MODE_BLOCK, PIPE_FIX>(FLAG_READY[slot]);
    }

    // Drain remaining DONE flags so FFTS hardware counters stay balanced across invocations
    const int64_t pendingStart = (iter >= 2) ? (iter - 2) : 0;
    for (int64_t p = pendingStart; p < iter; ++p) {
        const int32_t slot = static_cast<int32_t>(p & 1);
        CrossCoreWaitFlag(FLAG_DONE[slot]);
    }
    mm.End();
}

template <typename T>
__aicore__ inline void ConvTranspose2DCube<T>::IssueColBatch(
    const GlobalTensor<float>& wsSlotGm, int32_t bStart, int32_t bEnd,
    const uint32_t* taskWsOff, const uint16_t* taskCnt, const uint8_t* taskQRem)
{
    LocalTensor<float> colLocal = colQueue_.AllocTensor<float>();
    for (int32_t t = bStart; t < bEnd; ++t) {
        const uint32_t cnt = static_cast<uint32_t>(taskCnt[t]);
        const uint8_t qRem = taskQRem[t];
        DataCopyExtParams copyInParams{1, cnt * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padInParams{qRem > 0, qRem, 0, 0.0f};
        DataCopyPad(
            colLocal[static_cast<int64_t>(t - bStart) * static_cast<int64_t>(colRowStride_)],
            wsSlotGm[taskWsOff[t]], copyInParams, padInParams);
    }
    colQueue_.EnQue(colLocal);
}

template <typename T>
__aicore__ inline void ConvTranspose2DCube<T>::IssueFastAivRow(
    const GlobalTensor<float>& wsSlotGm, int64_t coLocal, int64_t ohIdx,
    int64_t ihStart, int64_t ihEnd, int64_t nAct, RowTaskMeta& meta)
{
    LocalTensor<float> colLocal = colQueue_.AllocTensor<float>();
    const int64_t wsCoBase = coLocal * wCoutStride_ * nAct;
    int32_t numTasks = 0;

    for (int64_t kh = 0; kh < kH_; ++kh) {
        int64_t ih = 0;
        if (!MapOhKhToIh(ohIdx, kh, padding_, dilation_, stride_, hIn_, ih) || ih < ihStart || ih >= ihEnd) {
            continue;
        }
        const int64_t wsKhBase = wsCoBase + kh * kW_ * nAct;
        const int64_t ihLocalOff = (ih - ihStart) * wIn_;

        for (int64_t kw = 0; kw < kW_; ++kw) {
            const int32_t cnt = static_cast<int32_t>(kwCnt_[kw]);
            if (cnt <= 0) {
                continue;
            }
            const uint8_t qRem = kwQRem_[kw];
            DataCopyExtParams copyInParams{
                1, static_cast<uint32_t>(cnt) * static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> padInParams{qRem > 0, qRem, 0, 0.0f};
            DataCopyPad(
                colLocal[static_cast<int64_t>(numTasks) * static_cast<int64_t>(colRowStride_)],
                wsSlotGm[wsKhBase + kw * nAct + ihLocalOff + kwIwBegin_[kw]], copyInParams, padInParams);
            meta.accOff[numTasks] = kwAccOff_[kw];
            meta.cnt[numTasks] = static_cast<uint16_t>(cnt);
            meta.qRem[numTasks] = qRem;
            meta.rw[numTasks] = kwRw_[kw];
            ++numTasks;
        }
    }
    meta.numTasks = numTasks;
    colQueue_.EnQue(colLocal);
}

template <typename T>
__aicore__ inline void ConvTranspose2DCube<T>::BuildMultiRowBatchMeta(
    int64_t ohBStart, int64_t curBatch, int64_t ihStart, int64_t ihEnd, int64_t nAct, MultiRowTaskMeta& meta)
{
    const bool tileDcAligned = ((nAct & 7) == 0) && ((wsSlotElems_ & 7) == 0);
    uint32_t curUbFloats = 0;
    int32_t numTasks = 0;

    for (int64_t kh = 0; kh < kH_; ++kh) {
        const int64_t rowShift = padding_ - kh * dilation_;
        int64_t ihFirst = CeilDiv(ohBStart + rowShift, stride_);
        if (ihFirst < ihStart) {
            ihFirst = ihStart;
        }
        int64_t ihLast = FloorDiv(ohBStart + curBatch - 1 + rowShift, stride_) + 1;
        if (ihLast > ihEnd) {
            ihLast = ihEnd;
        }
        if (ihFirst >= ihLast) {
            continue;
        }
        const int64_t m = ihLast - ihFirst;
        const int64_t ohFirstLocal = (ihFirst * stride_ - rowShift) - ohBStart;
        int64_t ph = 0;
        int64_t qhStart = ohFirstLocal;
        if (stride_ == 2) {
            ph = ohFirstLocal & 1;
            qhStart = ohFirstLocal >> 1;
        } else if (stride_ > 2) {
            ph = ohFirstLocal % stride_;
            qhStart = ohFirstLocal / stride_;
        }
        const int64_t khBaseOff = kh * kW_ * nAct + (ihFirst - ihStart) * wIn_;

        for (int64_t kw = 0; kw < kW_; ++kw) {
            const int32_t cnt = static_cast<int32_t>(kwCnt_[kw]);
            if (cnt <= 0) {
                continue;
            }
            const uint8_t qRem = kwQRem_[kw];
            const int64_t rw = static_cast<int64_t>(kwRw_[kw]);
            const int64_t qAligned = static_cast<int64_t>(kwQAligned_[kw]);
            const int64_t accDstStart = ((ph * stride_ + rw) * maxQh_ + qhStart) * qStride_ + qAligned;
            const uint8_t contig = (kwContig_[kw] != 0 && qStride_ <= colRowStride_) ? 1 : 0;
            const uint8_t rightPad = (contig != 0) ? kwRightPad_[kw] : 0;
            const int64_t rowUbStride = (contig != 0)
                ? static_cast<int64_t>(qStride_)
                : static_cast<int64_t>(kwUbStride_[kw]);
            meta.srcRelOff[numTasks] = static_cast<uint32_t>(khBaseOff + kw * nAct + kwIwBegin_[kw]);
            meta.ubBaseBlock[numTasks] = static_cast<uint16_t>(curUbFloats >> 3);
            meta.accDstStart[numTasks] = static_cast<uint16_t>(accDstStart);
            meta.ubRowStride[numTasks] = static_cast<uint16_t>(rowUbStride);
            meta.vecCount[numTasks] = static_cast<uint16_t>(cnt + static_cast<int32_t>(qRem));
            meta.cnt[numTasks] = static_cast<uint16_t>(cnt);
            meta.qRem[numTasks] = qRem;
            meta.rightPad[numTasks] = rightPad;
            meta.useDc[numTasks] = (tileDcAligned && kwUseDc_[kw] != 0) ? 1 : 0;
            meta.bucketId[numTasks] = static_cast<uint8_t>(ph * stride_ + rw);
            meta.contigAdd[numTasks] = contig;
            meta.mRows[numTasks] = static_cast<uint8_t>(m);
            curUbFloats += static_cast<uint32_t>(m * rowUbStride);
            ++numTasks;
        }
    }
    meta.numTasks = numTasks;
}

template <typename T>
__aicore__ inline void ConvTranspose2DCube<T>::IssueMultiRowFromMeta(
    const GlobalTensor<float>& wsSlotGm, int64_t wsCoBase, const MultiRowTaskMeta& meta)
{
    LocalTensor<float> colLocal = colQueue_.AllocTensor<float>();
    for (int32_t t = 0; t < meta.numTasks; ++t) {
        const uint32_t cnt = static_cast<uint32_t>(meta.cnt[t]);
        const int64_t gmGapFloats = wIn_ - static_cast<int64_t>(cnt);
        const int64_t srcIdx = wsCoBase + static_cast<int64_t>(meta.srcRelOff[t]);
        const uint32_t ubOff = static_cast<uint32_t>(meta.ubBaseBlock[t]) << 3;
        if (meta.useDc[t] != 0) {
            if (gmGapFloats == 0) {
                DataCopy(colLocal[ubOff], wsSlotGm[srcIdx], static_cast<uint32_t>(meta.mRows[t]) * cnt);
            } else {
                DataCopyParams dcParams{
                    static_cast<uint16_t>(meta.mRows[t]),
                    static_cast<uint16_t>(cnt >> 3),
                    static_cast<uint16_t>(gmGapFloats >> 3),
                    0};
                DataCopy(colLocal[ubOff], wsSlotGm[srcIdx], dcParams);
            }
        } else {
            const uint8_t qRem = meta.qRem[t];
            const uint8_t rightPad = meta.rightPad[t];
            DataCopyExtParams copyInParams{
                static_cast<uint16_t>(meta.mRows[t]),
                cnt * static_cast<uint32_t>(sizeof(float)),
                static_cast<uint32_t>(gmGapFloats * static_cast<int64_t>(sizeof(float))),
                0, 0};
            DataCopyPadExtParams<float> padInParams{(qRem > 0) || (rightPad > 0), qRem, rightPad, 0.0f};
            DataCopyPad(colLocal[ubOff], wsSlotGm[srcIdx], copyInParams, padInParams);
        }
    }
    colQueue_.EnQue(colLocal);
}

template <typename T>
__aicore__ inline void ConvTranspose2DCube<T>::IssueMultiRowBatch(
    const GlobalTensor<float>& wsSlotGm, int64_t coLocal, int64_t ohBStart, int64_t curBatch,
    int64_t ihStart, int64_t ihEnd, int64_t nAct, MultiRowTaskMeta& meta)
{
    LocalTensor<float> colLocal = colQueue_.AllocTensor<float>();
    const int64_t wsCoBase = coLocal * wCoutStride_ * nAct;
    const bool tileDcAligned = ((nAct & 7) == 0) && ((wsSlotElems_ & 7) == 0);
    uint32_t curUbFloats = 0;
    int32_t numTasks = 0;

    for (int64_t kh = 0; kh < kH_; ++kh) {
        const int64_t rowShift = padding_ - kh * dilation_;
        int64_t ihFirst = CeilDiv(ohBStart + rowShift, stride_);
        if (ihFirst < ihStart) {
            ihFirst = ihStart;
        }
        int64_t ihLast = FloorDiv(ohBStart + curBatch - 1 + rowShift, stride_) + 1;
        if (ihLast > ihEnd) {
            ihLast = ihEnd;
        }
        if (ihFirst >= ihLast) {
            continue;
        }
        const int64_t m = ihLast - ihFirst;
        const int64_t ohFirstLocal = (ihFirst * stride_ - rowShift) - ohBStart;
        int64_t ph = 0;
        int64_t qhStart = ohFirstLocal;
        if (stride_ == 2) {
            ph = ohFirstLocal & 1;
            qhStart = ohFirstLocal >> 1;
        } else if (stride_ > 2) {
            ph = ohFirstLocal % stride_;
            qhStart = ohFirstLocal / stride_;
        }
        const int64_t wsKhBase = wsCoBase + kh * kW_ * nAct;
        const int64_t ihBaseOff = (ihFirst - ihStart) * wIn_;

        for (int64_t kw = 0; kw < kW_; ++kw) {
            const int32_t cnt = static_cast<int32_t>(kwCnt_[kw]);
            if (cnt <= 0) {
                continue;
            }
            const uint8_t qRem = kwQRem_[kw];
            const int64_t rw = static_cast<int64_t>(kwRw_[kw]);
            const int64_t qAligned = static_cast<int64_t>(kwQAligned_[kw]);
            const int64_t accDstStart = ((ph * stride_ + rw) * maxQh_ + qhStart) * qStride_ + qAligned;
            const uint8_t contig = (kwContig_[kw] != 0 && qStride_ <= colRowStride_) ? 1 : 0;
            const uint8_t rightPad = (contig != 0) ? kwRightPad_[kw] : 0;
            const int64_t rowUbStride = (contig != 0)
                ? static_cast<int64_t>(qStride_)
                : static_cast<int64_t>(kwUbStride_[kw]);
            const int64_t gmGapFloats = wIn_ - cnt;
            const int64_t srcIdx = wsKhBase + kw * nAct + ihBaseOff + kwIwBegin_[kw];
            if (tileDcAligned && kwUseDc_[kw] != 0) {
                DataCopyParams dcParams{
                    static_cast<uint16_t>(m),
                    static_cast<uint16_t>(cnt >> 3),
                    static_cast<uint16_t>(gmGapFloats >> 3),
                    0};
                DataCopy(colLocal[curUbFloats], wsSlotGm[srcIdx], dcParams);
            } else {
                DataCopyExtParams copyInParams{
                    static_cast<uint16_t>(m),
                    static_cast<uint32_t>(cnt) * static_cast<uint32_t>(sizeof(float)),
                    static_cast<uint32_t>(gmGapFloats * static_cast<int64_t>(sizeof(float))),
                    0, 0};
                DataCopyPadExtParams<float> padInParams{(qRem > 0) || (rightPad > 0), qRem, rightPad, 0.0f};
                DataCopyPad(colLocal[curUbFloats], wsSlotGm[srcIdx], copyInParams, padInParams);
            }
            meta.ubBaseBlock[numTasks] = static_cast<uint16_t>(curUbFloats >> 3);
            meta.accDstStart[numTasks] = static_cast<uint16_t>(accDstStart);
            meta.ubRowStride[numTasks] = static_cast<uint16_t>(rowUbStride);
            meta.vecCount[numTasks] = static_cast<uint16_t>(cnt + static_cast<int32_t>(qRem));
            meta.bucketId[numTasks] = static_cast<uint8_t>(ph * stride_ + rw);
            meta.contigAdd[numTasks] = contig;
            meta.mRows[numTasks] = static_cast<uint8_t>(m);
            curUbFloats += static_cast<uint32_t>(m * rowUbStride);
            ++numTasks;
        }
    }
    meta.numTasks = numTasks;
    colQueue_.EnQue(colLocal);
}

template <typename T>
__aicore__ inline void ConvTranspose2DCube<T>::EmitMultiRowOutput(
    LocalTensor<float>& accLocal, int64_t nIdx, int64_t coIdx, int64_t ohBStart,
    int64_t curBatch, int64_t owStart, int64_t curOwLen)
{
    EmitMultiRowOutputImpl(
        outputQueueY_, yFloatBuf_, gatherOffBuf_, yGm_, accLocal,
        yBatchStride_, yChannelStride_, wOut_, stride_, qStride_, ohBatch_,
        nIdx, coIdx, ohBStart, curBatch, owStart, curOwLen);
}

template <typename T>
__aicore__ inline void ConvTranspose2DCube<T>::ProcessAivRowTile(
    const GlobalTensor<float>& wsSlotGm, int64_t nIdx, int64_t coIdx, int64_t coLocal,
    int64_t ohIdx, int64_t ihStart, int64_t ihEnd, int64_t nAct,
    int64_t owStart, int64_t curOwLen, float biasVal)
{
    LocalTensor<float> accLocal = accBuf_.Get<float>();
    Duplicate(accLocal, biasVal, static_cast<int32_t>(stride_ * qStride_));
    PipeBarrier<PIPE_V>();

    if (ihEnd > ihStart) {
        constexpr int32_t MAX_TASKS = 256;
        uint32_t taskWsOff[MAX_TASKS];
        uint16_t taskAccOff[MAX_TASKS];
        uint16_t taskCnt[MAX_TASKS];
        uint8_t taskQRem[MAX_TASKS];
        int32_t numTasks = 0;

        const bool useKwTable = kwTableValid_ && (owStart == 0) && (curOwLen == wOut_);
        const int64_t owEnd = owStart + curOwLen;
        const int64_t wsCoBase = coLocal * wCoutStride_ * nAct;

        for (int64_t kh = 0; kh < kH_; ++kh) {
            int64_t ih = 0;
            if (!MapOhKhToIh(ohIdx, kh, padding_, dilation_, stride_, hIn_, ih) || ih < ihStart || ih >= ihEnd) {
                continue;
            }
            const int64_t wsKhBase = wsCoBase + kh * kW_ * nAct;
            const int64_t ihLocalOff = (ih - ihStart) * wIn_;

            for (int64_t kw = 0; kw < kW_; ++kw) {
                int64_t iwBegin = 0;
                int64_t cnt = 0;
                int64_t qRem = 0;
                int64_t accOffset = 0;
                if (useKwTable) {
                    cnt = kwCnt_[kw];
                    if (cnt <= 0) {
                        continue;
                    }
                    iwBegin = kwIwBegin_[kw];
                    qRem = kwQRem_[kw];
                    accOffset = kwAccOff_[kw];
                } else {
                    const int64_t colShift = padding_ - kw * dilation_;
                    iwBegin = CeilDiv(owStart + colShift, stride_);
                    if (iwBegin < 0) {
                        iwBegin = 0;
                    }
                    int64_t iwEnd = FloorDiv(owEnd - 1 + colShift, stride_) + 1;
                    if (iwEnd > wIn_) {
                        iwEnd = wIn_;
                    }
                    if (iwBegin >= iwEnd) {
                        continue;
                    }
                    cnt = iwEnd - iwBegin;
                    const int64_t owLocalBegin = (iwBegin * stride_ - colShift) - owStart;
                    const int64_t rw = owLocalBegin % stride_;
                    const int64_t qBegin = owLocalBegin / stride_;
                    qRem = qBegin & 7;
                    const int64_t qAligned = qBegin - qRem;
                    accOffset = rw * qStride_ + qAligned;
                }

                if (numTasks < MAX_TASKS) {
                    taskWsOff[numTasks] = static_cast<uint32_t>(wsKhBase + kw * nAct + ihLocalOff + iwBegin);
                    taskAccOff[numTasks] = static_cast<uint16_t>(accOffset);
                    taskCnt[numTasks] = static_cast<uint16_t>(cnt);
                    taskQRem[numTasks] = static_cast<uint8_t>(qRem);
                    ++numTasks;
                }
            }
        }

        const int32_t batchSize = (colBatchSlots_ > 0) ? colBatchSlots_ : 1;
        const int32_t numBatches = (numTasks + batchSize - 1) / batchSize;
        if (numBatches > 0) {
            const int32_t firstEnd = (batchSize < numTasks) ? batchSize : numTasks;
            IssueColBatch(wsSlotGm, 0, firstEnd, taskWsOff, taskCnt, taskQRem);

            for (int32_t b = 0; b < numBatches; ++b) {
                const int32_t bStart = b * batchSize;
                const int32_t bEnd = (bStart + batchSize < numTasks) ? (bStart + batchSize) : numTasks;
                if (b + 1 < numBatches) {
                    const int32_t nextStart = (b + 1) * batchSize;
                    const int32_t nextEnd = (nextStart + batchSize < numTasks) ? (nextStart + batchSize) : numTasks;
                    IssueColBatch(wsSlotGm, nextStart, nextEnd, taskWsOff, taskCnt, taskQRem);
                }

                LocalTensor<float> colReady = colQueue_.DeQue<float>();
                for (int32_t t = bStart; t < bEnd; ++t) {
                    const int32_t vecCount = static_cast<int32_t>(taskCnt[t]) + static_cast<int32_t>(taskQRem[t]);
                    const int64_t colOff = static_cast<int64_t>(t - bStart) * static_cast<int64_t>(colRowStride_);
                    Add(accLocal[taskAccOff[t]], accLocal[taskAccOff[t]], colReady[colOff], vecCount);
                    PipeBarrier<PIPE_V>();
                }
                colQueue_.FreeTensor(colReady);
            }
        }
    }

    EmitMultiRowOutput(accLocal, nIdx, coIdx, ohIdx, 1, owStart, curOwLen);
}

template <typename T>
__aicore__ inline void ConvTranspose2DCube<T>::ProcessAiv()
{
    constexpr uint16_t FLAG_READY[2] = {0, 1};
    constexpr uint16_t FLAG_DONE[2] = {2, 3};

    int64_t iter = 0;
    int64_t loadedBiasCoStart = -1;
    for (int64_t tileIdx = tileBegin_; tileIdx < tileEnd_; ++tileIdx, ++iter) {
        const int32_t slot = static_cast<int32_t>(iter & 1);
        CrossCoreWaitFlag(FLAG_READY[slot]);

        int64_t nIdx = 0;
        int64_t coStart = 0;
        int64_t coCnt = 0;
        int64_t ohStart = 0;
        int64_t ohCnt = 0;
        int64_t ihStart = 0;
        int64_t ihEnd = 0;
        DecodeTile(tileIdx, nIdx, coStart, coCnt, ohStart, ohCnt, ihStart, ihEnd);

        const int64_t nAct = (ihEnd > ihStart) ? ((ihEnd - ihStart) * wIn_) : 0;
        const GlobalTensor<float> wsSlotGm = wsGm_[(aicId_ * 2 + slot) * wsSlotElems_];
        const int64_t tileRows = coCnt * ohCnt;
        const int64_t rowBegin = (subId_ == 0) ? 0 : (tileRows / 2);
        const int64_t rowFinish = (subId_ == 0) ? (tileRows / 2) : tileRows;

        if (hasBias_ != 0 && rowBegin < rowFinish && coStart != loadedBiasCoStart) {
            if (loadedBiasCoStart >= 0) {
                SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
            }
            LocalTensor<float> biasLocal = biasBuf_.Get<float>();
            DataCopyExtParams copyBiasParams{1, static_cast<uint32_t>(coCnt * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
            DataCopyPadExtParams<float> padBiasParams{false, 0, 0, 0.0f};
            DataCopyPad(biasLocal, bGm_[coStart], copyBiasParams, padBiasParams);
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            loadedBiasCoStart = coStart;
        }

        if (ihEnd <= ihStart && rowBegin < rowFinish) {
            int64_t lastCo = -1;
            float biasVal = 0.0f;
            for (int64_t r = rowBegin; r < rowFinish; ++r) {
                const int64_t coLocal = r / ohCnt;
                const int64_t ohLocal = r % ohCnt;
                const int64_t coIdx = coStart + coLocal;
                const int64_t ohIdx = ohStart + ohLocal;
                if (coIdx != lastCo) {
                    biasVal = (hasBias_ != 0) ? biasBuf_.Get<float>().GetValue(coLocal) : 0.0f;
                    lastCo = coIdx;
                }
                for (int64_t owStart = 0; owStart < wOut_; owStart += owTile_) {
                    int64_t curOwLen = wOut_ - owStart;
                    if (curOwLen > owTile_) {
                        curOwLen = owTile_;
                    }
                    LocalTensor<T> outLocal = outputQueueY_.AllocTensor<T>();
                    if constexpr (sizeof(T) == 4) {
                        Duplicate(outLocal, biasVal, static_cast<int32_t>(curOwLen));
                    } else {
                        LocalTensor<float> accLocal = accBuf_.Get<float>();
                        Duplicate(accLocal, biasVal, static_cast<int32_t>(curOwLen));
                        PipeBarrier<PIPE_V>();
                        Cast(outLocal, accLocal, RoundMode::CAST_RINT, static_cast<int32_t>(curOwLen));
                    }
                    outputQueueY_.EnQue(outLocal);
                    LocalTensor<T> outReady = outputQueueY_.DeQue<T>();
                    const int64_t yOffset = nIdx * yBatchStride_ + coIdx * yChannelStride_ + ohIdx * wOut_ + owStart;
                    DataCopyExtParams copyOutParams{1, static_cast<uint32_t>(curOwLen * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
                    DataCopyPad(yGm_[yOffset], outReady, copyOutParams);
                    outputQueueY_.FreeTensor(outReady);
                }
            }
        } else if (ohBatch_ > 1 && owTile_ >= wOut_ && kwTableValid_ && (kH_ * kW_ <= 256) &&
            (ihEnd > ihStart) && (coCnt >= 2)) {
            int64_t splitCo = CeilAlign(coCnt / 2, coSplitAlign_);
            if (splitCo > coCnt) {
                splitCo = coCnt;
            }
            const int64_t coBegin = (subId_ == 0) ? 0 : splitCo;
            const int64_t coEnd = (subId_ == 0) ? splitCo : coCnt;
            if (coBegin < coEnd) {
                const int64_t coWsStride = wCoutStride_ * nAct;
                const int32_t accInitElems = (stride_ == 1)
                    ? static_cast<int32_t>(ohBatch_ * qStride_)
                    : static_cast<int32_t>(stride_ * stride_ * maxQh_ * qStride_);
                MultiRowTaskMeta batchMeta;
                for (int64_t ohPos = 0; ohPos < ohCnt; ohPos += ohBatch_) {
                    int64_t curBatch = ohCnt - ohPos;
                    if (curBatch > ohBatch_) {
                        curBatch = ohBatch_;
                    }
                    BuildMultiRowBatchMeta(ohStart + ohPos, curBatch, ihStart, ihEnd, nAct, batchMeta);
                    const bool fuseBias0 = (stride_ == 1) && (batchMeta.numTasks > 0) &&
                        (batchMeta.contigAdd[0] != 0) && (batchMeta.accDstStart[0] == 0) &&
                        (static_cast<int64_t>(batchMeta.mRows[0]) == curBatch);
                    uint64_t fullBucketMask = 0ULL;
                    if (stride_ >= 2 && stride_ <= 8) {
                        uint64_t seenBucketMask = 0ULL;
                        for (int32_t t = 0; t < batchMeta.numTasks; ++t) {
                            const uint64_t b = static_cast<uint64_t>(batchMeta.bucketId[t]);
                            const uint64_t bit = 1ULL << b;
                            if ((seenBucketMask & bit) == 0ULL) {
                                seenBucketMask |= bit;
                                if (batchMeta.contigAdd[t] != 0 &&
                                    static_cast<int64_t>(batchMeta.mRows[t]) == maxQh_ &&
                                    static_cast<int64_t>(batchMeta.accDstStart[t]) == static_cast<int64_t>(b) * maxQh_ * qStride_) {
                                    fullBucketMask |= bit;
                                }
                            }
                        }
                    }
                    const uint64_t allBucketsMask = (stride_ >= 2 && stride_ <= 8)
                        ? ((1ULL << (stride_ * stride_)) - 1ULL) : 0ULL;
                    const bool fuseStrideBias = (stride_ >= 2 && stride_ <= 8) && (fullBucketMask == allBucketsMask);
                    const int32_t initCount = (stride_ == 1)
                        ? static_cast<int32_t>(curBatch * qStride_)
                        : accInitElems;
                    IssueMultiRowFromMeta(wsSlotGm, coBegin * coWsStride, batchMeta);
                    for (int64_t c = coBegin; c < coEnd; ++c) {
                        if (c + 1 < coEnd) {
                            IssueMultiRowFromMeta(wsSlotGm, (c + 1) * coWsStride, batchMeta);
                        }
                        const float biasVal = (hasBias_ != 0) ? biasBuf_.Get<float>().GetValue(c) : 0.0f;
                        LocalTensor<float> accLocal = accBuf_.Get<float>();
                        if (!fuseBias0 && !fuseStrideBias) {
                            Duplicate(accLocal, biasVal, initCount);
                            PipeBarrier<PIPE_V>();
                        }
                        LocalTensor<float> colReady = colQueue_.DeQue<float>();
                        uint64_t dirtyMask = 0ULL;
                        uint64_t initBucketMask = 0ULL;
                        for (int32_t t = 0; t < batchMeta.numTasks; ++t) {
                            uint64_t bit = 0ULL;
                            if (stride_ <= 8) {
                                bit = 1ULL << batchMeta.bucketId[t];
                                if ((dirtyMask & bit) != 0ULL) {
                                    PipeBarrier<PIPE_V>();
                                    dirtyMask = 0ULL;
                                }
                                dirtyMask |= bit;
                            }
                            const uint32_t mRows = batchMeta.mRows[t];
                            const int32_t vecCount = static_cast<int32_t>(batchMeta.vecCount[t]);
                            const int64_t colBase = static_cast<int64_t>(batchMeta.ubBaseBlock[t]) << 3;
                            const int64_t ubStride = static_cast<int64_t>(batchMeta.ubRowStride[t]);
                            const int64_t dstStart = static_cast<int64_t>(batchMeta.accDstStart[t]);
                            if (batchMeta.contigAdd[t] != 0) {
                                const int32_t totalAddElems = static_cast<int32_t>(mRows) * qStride_;
                                const bool isFirstInit = (t == 0 && fuseBias0) ||
                                    (fuseStrideBias && ((initBucketMask & bit) == 0ULL) &&
                                     static_cast<int64_t>(mRows) == maxQh_ &&
                                     dstStart == static_cast<int64_t>(batchMeta.bucketId[t]) * maxQh_ * qStride_);
                                if (isFirstInit) {
                                    initBucketMask |= bit;
                                    if (hasBias_ != 0) {
                                        Adds(accLocal[dstStart], colReady[colBase], biasVal, totalAddElems);
                                    } else {
                                        DataCopy(accLocal[dstStart], colReady[colBase], static_cast<uint32_t>(totalAddElems));
                                    }
                                } else {
                                    Add(accLocal[dstStart], accLocal[dstStart], colReady[colBase], totalAddElems);
                                }
                            } else {
                                for (uint32_t j = 0; j < mRows; ++j) {
                                    Add(accLocal[dstStart + static_cast<int64_t>(j) * qStride_],
                                        accLocal[dstStart + static_cast<int64_t>(j) * qStride_],
                                        colReady[colBase + static_cast<int64_t>(j) * ubStride], vecCount);
                                }
                            }
                            if (stride_ > 8) {
                                PipeBarrier<PIPE_V>();
                            }
                        }
                        if (stride_ <= 8 && batchMeta.numTasks > 0) {
                            PipeBarrier<PIPE_V>();
                        }
                        colQueue_.FreeTensor(colReady);
                        EmitMultiRowOutput(accLocal, nIdx, coStart + c, ohStart + ohPos, curBatch, 0, wOut_);
                    }
                }
            }
        } else if (ohBatch_ > 1 && owTile_ >= wOut_ && kwTableValid_ && (kH_ * kW_ <= 256) &&
            (ihEnd > ihStart) && (rowBegin < rowFinish)) {
            int64_t curR = rowBegin;
            int64_t curCo = rowBegin / ohCnt;
            int64_t curOh = rowBegin % ohCnt;
            int64_t curBatch = CalcMultiBatchLen(curR, rowFinish, curOh, ohCnt, ohBatch_);
            int64_t lastCo = -1;
            float biasVal = 0.0f;
            int32_t curSlot = 0;
            MultiRowTaskMeta meta[2];
            const int32_t accInitElems = (stride_ == 1)
                ? static_cast<int32_t>(ohBatch_ * qStride_)
                : static_cast<int32_t>(stride_ * stride_ * maxQh_ * qStride_);

            IssueMultiRowBatch(wsSlotGm, curCo, ohStart + curOh, curBatch, ihStart, ihEnd, nAct, meta[0]);
            while (curR < rowFinish) {
                const int64_t nxtR = curR + curBatch;
                int64_t nxtCo = curCo;
                int64_t nxtOh = curOh + curBatch;
                int64_t nxtBatch = 0;
                if (nxtR < rowFinish) {
                    if (nxtOh >= ohCnt) {
                        nxtOh = 0;
                        ++nxtCo;
                    }
                    nxtBatch = CalcMultiBatchLen(nxtR, rowFinish, nxtOh, ohCnt, ohBatch_);
                    IssueMultiRowBatch(
                        wsSlotGm, nxtCo, ohStart + nxtOh, nxtBatch, ihStart, ihEnd, nAct, meta[curSlot ^ 1]);
                }

                if (curCo != lastCo) {
                    biasVal = (hasBias_ != 0) ? biasBuf_.Get<float>().GetValue(curCo) : 0.0f;
                    lastCo = curCo;
                }

                const MultiRowTaskMeta& curMeta = meta[curSlot];
                const bool fuseBias0 = (stride_ == 1) && (curMeta.numTasks > 0) &&
                    (curMeta.contigAdd[0] != 0) && (curMeta.accDstStart[0] == 0) &&
                    (static_cast<int64_t>(curMeta.mRows[0]) == curBatch);
                uint64_t fullBucketMask = 0ULL;
                if (stride_ >= 2 && stride_ <= 8) {
                    uint64_t seenBucketMask = 0ULL;
                    for (int32_t t = 0; t < curMeta.numTasks; ++t) {
                        const uint64_t b = static_cast<uint64_t>(curMeta.bucketId[t]);
                        const uint64_t bit = 1ULL << b;
                        if ((seenBucketMask & bit) == 0ULL) {
                            seenBucketMask |= bit;
                            if (curMeta.contigAdd[t] != 0 &&
                                static_cast<int64_t>(curMeta.mRows[t]) == maxQh_ &&
                                static_cast<int64_t>(curMeta.accDstStart[t]) == static_cast<int64_t>(b) * maxQh_ * qStride_) {
                                fullBucketMask |= bit;
                            }
                        }
                    }
                }
                const uint64_t allBucketsMask = (stride_ >= 2 && stride_ <= 8)
                    ? ((1ULL << (stride_ * stride_)) - 1ULL) : 0ULL;
                const bool fuseStrideBias = (stride_ >= 2 && stride_ <= 8) && (fullBucketMask == allBucketsMask);

                LocalTensor<float> accLocal = accBuf_.Get<float>();
                if (!fuseBias0 && !fuseStrideBias) {
                    const int32_t initCount = (stride_ == 1)
                        ? static_cast<int32_t>(curBatch * qStride_)
                        : accInitElems;
                    Duplicate(accLocal, biasVal, initCount);
                    PipeBarrier<PIPE_V>();
                }

                LocalTensor<float> colReady = colQueue_.DeQue<float>();
                uint64_t dirtyMask = 0ULL;
                uint64_t initBucketMask = 0ULL;
                for (int32_t t = 0; t < curMeta.numTasks; ++t) {
                    uint64_t bit = 0ULL;
                    if (stride_ <= 8) {
                        bit = 1ULL << curMeta.bucketId[t];
                        if ((dirtyMask & bit) != 0ULL) {
                            PipeBarrier<PIPE_V>();
                            dirtyMask = 0ULL;
                        }
                        dirtyMask |= bit;
                    }
                    const uint32_t mRows = curMeta.mRows[t];
                    const int32_t vecCount = static_cast<int32_t>(curMeta.vecCount[t]);
                    const int64_t colBase = static_cast<int64_t>(curMeta.ubBaseBlock[t]) << 3;
                    const int64_t ubStride = static_cast<int64_t>(curMeta.ubRowStride[t]);
                    const int64_t dstStart = static_cast<int64_t>(curMeta.accDstStart[t]);
                    if (curMeta.contigAdd[t] != 0) {
                        const int32_t totalAddElems = static_cast<int32_t>(mRows) * qStride_;
                        const bool isFirstInit = (t == 0 && fuseBias0) ||
                            (fuseStrideBias && ((initBucketMask & bit) == 0ULL) &&
                             static_cast<int64_t>(mRows) == maxQh_ &&
                             dstStart == static_cast<int64_t>(curMeta.bucketId[t]) * maxQh_ * qStride_);
                        if (isFirstInit) {
                            initBucketMask |= bit;
                            if (hasBias_ != 0) {
                                Adds(accLocal[dstStart], colReady[colBase], biasVal, totalAddElems);
                            } else {
                                DataCopy(accLocal[dstStart], colReady[colBase], static_cast<uint32_t>(totalAddElems));
                            }
                        } else {
                            Add(accLocal[dstStart], accLocal[dstStart], colReady[colBase], totalAddElems);
                        }
                    } else {
                        for (uint32_t j = 0; j < mRows; ++j) {
                            Add(accLocal[dstStart + static_cast<int64_t>(j) * qStride_],
                                accLocal[dstStart + static_cast<int64_t>(j) * qStride_],
                                colReady[colBase + static_cast<int64_t>(j) * ubStride], vecCount);
                        }
                    }
                    if (stride_ > 8) {
                        PipeBarrier<PIPE_V>();
                    }
                }
                if (stride_ <= 8 && curMeta.numTasks > 0) {
                    PipeBarrier<PIPE_V>();
                }
                colQueue_.FreeTensor(colReady);

                EmitMultiRowOutput(accLocal, nIdx, coStart + curCo, ohStart + curOh, curBatch, 0, wOut_);
                curR = nxtR;
                curCo = nxtCo;
                curOh = nxtOh;
                curBatch = nxtBatch;
                curSlot ^= 1;
            }
        } else if (owTile_ >= wOut_ && kwTableValid_ && (kH_ * kW_ <= colBatchSlots_) &&
            (kH_ * kW_ <= 256) && (ihEnd > ihStart) && (rowBegin < rowFinish)) {
            int64_t curCo = rowBegin / ohCnt;
            int64_t curOh = rowBegin % ohCnt;
            int64_t lastCo = -1;
            float biasVal = 0.0f;
            RowTaskMeta meta[2];

            IssueFastAivRow(wsSlotGm, curCo, ohStart + curOh, ihStart, ihEnd, nAct, meta[0]);
            for (int64_t r = rowBegin; r < rowFinish; ++r) {
                const int32_t curSlot = static_cast<int32_t>((r - rowBegin) & 1);
                int64_t nxtCo = curCo;
                int64_t nxtOh = curOh + 1;
                if (r + 1 < rowFinish) {
                    if (nxtOh == ohCnt) {
                        nxtOh = 0;
                        ++nxtCo;
                    }
                    IssueFastAivRow(wsSlotGm, nxtCo, ohStart + nxtOh, ihStart, ihEnd, nAct, meta[curSlot ^ 1]);
                }

                if (curCo != lastCo) {
                    biasVal = (hasBias_ != 0) ? biasBuf_.Get<float>().GetValue(curCo) : 0.0f;
                    lastCo = curCo;
                }

                LocalTensor<float> accLocal = accBuf_.Get<float>();
                Duplicate(accLocal, biasVal, static_cast<int32_t>(stride_ * qStride_));
                PipeBarrier<PIPE_V>();

                LocalTensor<float> colReady = colQueue_.DeQue<float>();
                const RowTaskMeta& curMeta = meta[curSlot];
                uint64_t dirtyMask = 0ULL;
                for (int32_t t = 0; t < curMeta.numTasks; ++t) {
                    if (stride_ <= 64) {
                        const uint64_t bit = 1ULL << curMeta.rw[t];
                        if ((dirtyMask & bit) != 0ULL) {
                            PipeBarrier<PIPE_V>();
                            dirtyMask = 0ULL;
                        }
                        dirtyMask |= bit;
                    }
                    const int32_t vecCount = static_cast<int32_t>(curMeta.cnt[t]) + static_cast<int32_t>(curMeta.qRem[t]);
                    const int64_t colOff = static_cast<int64_t>(t) * static_cast<int64_t>(colRowStride_);
                    Add(accLocal[curMeta.accOff[t]], accLocal[curMeta.accOff[t]], colReady[colOff], vecCount);
                    if (stride_ > 64) {
                        PipeBarrier<PIPE_V>();
                    }
                }
                if (stride_ <= 64 && curMeta.numTasks > 0) {
                    PipeBarrier<PIPE_V>();
                }
                colQueue_.FreeTensor(colReady);

                EmitMultiRowOutput(accLocal, nIdx, coStart + curCo, ohStart + curOh, 1, 0, wOut_);
                curCo = nxtCo;
                curOh = nxtOh;
            }
        } else {
            int64_t lastCo = -1;
            float biasVal = 0.0f;
            for (int64_t r = rowBegin; r < rowFinish; ++r) {
                const int64_t coLocal = r / ohCnt;
                const int64_t ohLocal = r % ohCnt;
                const int64_t coIdx = coStart + coLocal;
                const int64_t ohIdx = ohStart + ohLocal;
                if (coIdx != lastCo) {
                    biasVal = (hasBias_ != 0) ? biasBuf_.Get<float>().GetValue(coLocal) : 0.0f;
                    lastCo = coIdx;
                }
                for (int64_t owStart = 0; owStart < wOut_; owStart += owTile_) {
                    int64_t curOwLen = wOut_ - owStart;
                    if (curOwLen > owTile_) {
                        curOwLen = owTile_;
                    }
                    ProcessAivRowTile(
                        wsSlotGm, nIdx, coIdx, coLocal, ohIdx, ihStart, ihEnd, nAct, owStart, curOwLen, biasVal);
                }
            }
        }

        CrossCoreSetFlag<CROSS_MODE_BLOCK, PIPE_MTE2>(FLAG_DONE[slot]);
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DCube<T>::Process()
{
    if (aicId_ >= usedCoreNum_) {
        return;
    }
    if ASCEND_IS_AIC {
        ProcessAic();
    }
    if ASCEND_IS_AIV {
        ProcessAiv();
    }
}

template <typename T>
class ConvTranspose2DDirectConv {
public:
    __aicore__ inline ConvTranspose2DDirectConv() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace, const ConvTranspose2DTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void WaitWsReady();

    static constexpr int64_t C0 = (sizeof(T) == 2) ? 16 : 8;
    static constexpr int64_t FRAC_ELEMS = 16 * C0;
    static constexpr int64_t ALIGN_ELEMS = (sizeof(T) == 2) ? 16 : 8;
    static constexpr int64_t ALIGN_SHIFT = (sizeof(T) == 2) ? 4 : 3;
    static constexpr int64_t PACK_X_CHUNK = (sizeof(T) == 2) ? 256 : 128;
    static constexpr int64_t MAX_OUT_ELEMS = 16384 / static_cast<int64_t>(sizeof(T));
    static constexpr uint16_t FLAG_IN_READY = 0;
    static constexpr uint16_t FLAG_AIV_SYNC = 1;
    static constexpr uint16_t FLAG_Y_READY_0 = 2;
    static constexpr uint16_t FLAG_Y_READY_1 = 3;
    static constexpr uint16_t FLAG_Y_DONE_0 = 4;
    static constexpr uint16_t FLAG_Y_DONE_1 = 5;
    // y mode: the AIC's L1 fill is complete / the AIVs' global barrier over all L1 fills / every fill is complete
    static constexpr uint16_t FLAG_L1_DONE = 6;
    static constexpr uint16_t FLAG_L1_SYNC = 7;
    static constexpr uint16_t FLAG_L1_GO = 8;
    // y mode 3: the AIVs' weight pack is complete / every AIC holds its weights / every AIV may emit
    static constexpr uint16_t FLAG_W_SYNC = 9;
    static constexpr uint16_t FLAG_W_READY = 10;
    static constexpr uint16_t FLAG_WL_DONE = 11;
    static constexpr uint16_t FLAG_WL_SYNC = 12;
    static constexpr uint16_t FLAG_WL_GO = 13;
    static constexpr int64_t SPIN_E1 = 0;
    static constexpr int64_t SPIN_E2 = 0;
    static constexpr int64_t WS_READY_AIC_CYCLES = 0;
    // y mode 1: the AIC has entered its body, so the launch-time clear of the workspace front is over
    static constexpr uint16_t FLAG_AIC_UP = 14;

    __aicore__ inline void DecodeTile(
        int64_t tileIdx, int64_t& nIdx, int64_t& coBlk, int64_t& coStart, int64_t& coCnt,
        int64_t& qhStart, int64_t& qhCnt, int64_t& ihStart, int64_t& ihEnd);
    __aicore__ inline void ProcessAic();
    __aicore__ inline void ProcessAiv();
    __aicore__ inline void IssuePackXTask(int64_t task, int64_t numHwBlks, int64_t hwTotal);
    __aicore__ inline void BuildFp32TransposeOff(int64_t rows, int64_t cols, int64_t rowStride);
    __aicore__ inline void BuildFp32EmitTransOff();
    __aicore__ inline void PackWsXGlobal();
    __aicore__ inline void PackWsWGlobal();
    __aicore__ inline void PackWsBiasGlobal();
    __aicore__ inline void InitPolyphaseOffsets();
    __aicore__ inline void LoadL1AChunk(
        LocalTensor<T>& aBuf, int64_t nIdx, int64_t ihStart, int64_t ihLoadCnt,
        int64_t c1Start, int64_t c1Cur, int64_t wsSliceElems);
    __aicore__ inline void LoadL1YBand(const LocalTensor<T>& dst, int64_t nIdx, int64_t ihStart, int64_t ihLoadCnt);
    __aicore__ inline int32_t WbIndexOf(int64_t coBlk) const;
    __aicore__ inline void LoadL1WeightsAll(LocalTensor<T>& l1bBase, LocalTensor<float>* c1BiasAll);
    __aicore__ inline void EmitWsY(
        int64_t nIdx, int64_t coStart, int64_t coCnt, int64_t qhStart,
        int64_t mStart, int64_t mAct, const GlobalTensor<T>& wsYSlotGm);

    TPipe pipe_;
    TQue<QuePosition::A1, 1> qA1_;
    TQue<QuePosition::B1, 1> qB1_;
    TQue<QuePosition::A2, BUFFER_NUM> qA2_;
    TQue<QuePosition::B2, BUFFER_NUM> qB2_;
    TQue<QuePosition::CO1, BUFFER_NUM> qCO1_;
    TQue<QuePosition::C1, 16> qBiasC1_;
    TQue<QuePosition::C2, 1> qBiasC2_;

    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue_;
    TBuf<QuePosition::VECCALC> tmpHalfBuf_;
    TBuf<QuePosition::VECCALC> fp32TransOffBuf_;
    TBuf<QuePosition::VECCALC> yPhaseBuf_;
    TBuf<QuePosition::VECCALC> offBuf_;
    TBuf<QuePosition::VECCALC> partOffBuf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> wGm_;
    GlobalTensor<float> bGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<T> wsXGm_;
    GlobalTensor<T> wsWGm_;
    GlobalTensor<T> wsWGm2_;
    GlobalTensor<float> wsBiasGm_;
    GlobalTensor<T> wsYGm_;

    int64_t n_ = 0;
    int64_t cIn_ = 0;
    int64_t hIn_ = 0;
    int64_t wIn_ = 0;
    int64_t cOut_ = 0;
    int64_t kH_ = 0;
    int64_t kW_ = 0;
    int64_t hOut_ = 0;
    int64_t wOut_ = 0;
    int64_t stride_ = 1;
    int64_t s2_ = 1;
    int64_t padding_ = 0;
    int64_t dilation_ = 1;
    int64_t effDil_ = 1;
    int64_t kHEff_ = 1;
    int64_t kWEff_ = 1;
    int64_t kEffSize_ = 1;
    int64_t qhMin_ = 0;
    int64_t qwMin_ = 0;
    int64_t qH_ = 1;
    int64_t qW_ = 1;
    int64_t padTopEff_ = 0;
    int64_t padLeftEff_ = 0;
    int64_t padRightEff_ = 0;
    int64_t wsHStride_ = 1;
    int64_t extraZeroRows_ = 0;
    int64_t tEntry_ = 0;
    int64_t wsXTotalElems_ = 0;
    int64_t wsWPerCoBlkElems_ = 0;
    int64_t wsBiasPerCoBlkElems_ = 0;
    int64_t wsYSlotElems_ = 0;
    int64_t totalTiles_ = 0;
    int64_t coBlocks_ = 0;
    int64_t qhBlocks_ = 0;
    int64_t c1Total_ = 0;
    int64_t n1CoPerTile_ = 1;
    int64_t n1Max_ = 1;
    int64_t nPadMax_ = 16;
    int32_t hasBias_ = 0;
    int32_t usedCoreNum_ = 1;
    int32_t coTile_ = 16;
    int32_t qhTile_ = 1;
    int32_t mBase_ = 128;
    int32_t k1Base_ = 4;
    int32_t c1L1_ = 1;
    int32_t k1L1_ = 1;
    int32_t ihLoadMax_ = 1;
    int32_t tileOrder_ = 0;
    int32_t yMode_ = 0;
    int64_t l1SliceElems_ = 0;
    int64_t bandBegin_ = 0;
    int64_t bandCnt_ = 0;
    int32_t wbCnt_ = 0;
    int64_t wbCoBlk_[16] = {0};
    int32_t wSplit_ = 0;

    int64_t aicId_ = 0;
    int64_t subId_ = 0;
    int64_t tileBegin_ = 0;
    int64_t tileEnd_ = 0;
    int64_t xChannelStride_ = 0;
    int64_t xBatchStride_ = 0;
    int64_t wCoutStride_ = 0;
    int64_t wCinStride_ = 0;
    int64_t yChannelStride_ = 0;
    int64_t yBatchStride_ = 0;
    int64_t coSplitAlign_ = 1;
    int64_t wOutPad_ = 16;
    int64_t offChBatch_ = 1;
    bool fusePh2_ = false;
    int64_t fuseQhBatch_ = 1;
    int64_t lastBiasN1Co_ = -1;
    int64_t cachedPartQwBegin_ = -1;
    int64_t cachedPartQwCnt_ = -1;
};

template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::Init(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace, const ConvTranspose2DTilingData* tilingData)
{
    n_ = tilingData->n;
    cIn_ = tilingData->cIn;
    hIn_ = tilingData->hIn;
    wIn_ = tilingData->wIn;
    cOut_ = tilingData->cOut;
    kH_ = tilingData->kH;
    kW_ = tilingData->kW;
    hOut_ = tilingData->hOut;
    wOut_ = tilingData->wOut;
    stride_ = tilingData->stride;
    s2_ = stride_ * stride_;
    padding_ = tilingData->padding;
    dilation_ = tilingData->dilation;
    effDil_ = (stride_ == 1) ? dilation_ : 1;
    kHEff_ = (stride_ == 1) ? kH_ : CeilDiv(kH_, stride_);
    kWEff_ = (stride_ == 1) ? kW_ : CeilDiv(kW_, stride_);
    kEffSize_ = kHEff_ * kWEff_;

    if (stride_ == 1) {
        qhMin_ = 0;
        qwMin_ = 0;
        qH_ = hOut_;
        qW_ = wOut_;
        padTopEff_ = (kH_ - 1) * dilation_ - padding_;
        padLeftEff_ = (kW_ - 1) * dilation_ - padding_;
        padRightEff_ = padLeftEff_ + tilingData->outputPadding;
    } else {
        qhMin_ = FloorDiv(padding_, stride_);
        const int64_t qhMax = FloorDiv(hOut_ - 1 + padding_, stride_);
        qwMin_ = FloorDiv(padding_, stride_);
        const int64_t qwMax = FloorDiv(wOut_ - 1 + padding_, stride_);
        qH_ = qhMax - qhMin_ + 1;
        qW_ = qwMax - qwMin_ + 1;
        padTopEff_ = (kHEff_ - 1) - qhMin_;
        padLeftEff_ = (kWEff_ - 1) - qwMin_;
        padRightEff_ = qwMax - (wIn_ - 1);
    }

    wsXTotalElems_ = tilingData->wsSlotElems;
    wsWPerCoBlkElems_ = static_cast<int64_t>(tilingData->colRowStride);
    wsYSlotElems_ = static_cast<int64_t>(tilingData->reserved0);
    totalTiles_ = tilingData->totalTiles;
    coBlocks_ = tilingData->coBlocks;
    qhBlocks_ = tilingData->ohBlocks;
    hasBias_ = tilingData->hasBias;
    usedCoreNum_ = tilingData->usedCoreNum;
    coTile_ = tilingData->coTile;
    qhTile_ = tilingData->ohTile;
    mBase_ = tilingData->owTile;
    c1L1_ = tilingData->qStride;
    k1L1_ = tilingData->colBatchSlots;
    ihLoadMax_ = tilingData->rowsPerCore;
    tileOrder_ = tilingData->extraRows;
    yMode_ = tilingData->tinyTasksPerPair;
    k1Base_ = (tilingData->cacheW > 0) ? tilingData->cacheW : 4;
    wsHStride_ = (tilingData->ohBatch > 0) ? static_cast<int64_t>(tilingData->ohBatch) : hIn_;
    extraZeroRows_ = wsHStride_ - hIn_;

    c1Total_ = CeilDiv(cIn_, C0);
    if (yMode_ != 0) {
        l1SliceElems_ = c1Total_ * static_cast<int64_t>(ihLoadMax_) * wIn_ * C0;
    }
    n1CoPerTile_ = CeilDiv(static_cast<int64_t>(coTile_), 16);
    n1Max_ = n1CoPerTile_ * s2_;
    nPadMax_ = n1Max_ * 16;

    xChannelStride_ = hIn_ * wIn_;
    xBatchStride_ = cIn_ * xChannelStride_;
    wCoutStride_ = kH_ * kW_;
    wCinStride_ = cOut_ * wCoutStride_;
    yChannelStride_ = hOut_ * wOut_;
    yBatchStride_ = cOut_ * yChannelStride_;
    wOutPad_ = CeilAlign(wOut_, ALIGN_ELEMS);
    const int64_t lastCoBlkCnt = cOut_ - (coBlocks_ - 1) * static_cast<int64_t>(coTile_);
    fusePh2_ = (stride_ == 2) && (n1CoPerTile_ >= 2) && (lastCoBlkCnt > 16) &&
        ((qW_ % 16) == 0) && ((mBase_ % qW_) == 0) &&
        ((wOut_ % ALIGN_ELEMS) == 0) && (2 * wOut_ <= MAX_OUT_ELEMS) && (2 * wOut_ <= 4096);
    if (fusePh2_ && ((mBase_ / qW_) >= 4) && (8 * wOut_ <= MAX_OUT_ELEMS) && (8 * wOut_ <= 4096)) {
        fuseQhBatch_ = 4;
    } else if (fusePh2_ && ((mBase_ / qW_) >= 2) && (4 * wOut_ <= MAX_OUT_ELEMS) && (4 * wOut_ <= 4096)) {
        fuseQhBatch_ = 2;
    } else {
        fuseQhBatch_ = 1;
    }
    if (fusePh2_) {
        const int64_t fuseUnit = 2 * fuseQhBatch_ * wOut_;
        const int64_t offBudgetBytes = (sizeof(T) == 2) ? 32768 : 16384;
        offChBatch_ = offBudgetBytes / (fuseUnit * 4);
        const int64_t maxByOut = MAX_OUT_ELEMS / fuseUnit;
        if (offChBatch_ > maxByOut) {
            offChBatch_ = maxByOut;
        }
    } else {
        offChBatch_ = 16384 / (wOutPad_ * 4);
    }
    if (offChBatch_ > 16) {
        offChBatch_ = 16;
    }
    if (offChBatch_ < 1) {
        offChBatch_ = 1;
    }
    {
        int64_t a = ALIGN_ELEMS;
        int64_t b = yChannelStride_;
        while (b != 0) {
            const int64_t r = a % b;
            a = b;
            b = r;
        }
        coSplitAlign_ = ALIGN_ELEMS / ((a > 0) ? a : 1);
    }

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), static_cast<uint64_t>(n_ * xBatchStride_));
    wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(w), static_cast<uint64_t>(cIn_ * wCinStride_));
    if (hasBias_ != 0) {
        bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b), static_cast<uint64_t>(cOut_));
    }
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), static_cast<uint64_t>(n_ * yBatchStride_));

    GM_ADDR userWs = workspace - SYS_WS_BYTES;
    const uint64_t wsWTotal = static_cast<uint64_t>(coBlocks_) * static_cast<uint64_t>(wsWPerCoBlkElems_);
    wsBiasPerCoBlkElems_ = CeilAlign(nPadMax_, 64);
    const uint64_t wsBiasTotal = (hasBias_ != 0)
        ? (static_cast<uint64_t>(coBlocks_) * static_cast<uint64_t>(wsBiasPerCoBlkElems_))
        : 0ULL;
    GM_ADDR wWsPtr = userWs + ((yMode_ != 0) ? 0ULL : static_cast<uint64_t>(wsXTotalElems_) * sizeof(T));
    GM_ADDR biasWsPtr = wWsPtr + wsWTotal * sizeof(T);
    GM_ADDR yWsPtr = biasWsPtr + wsBiasTotal * sizeof(float);
    // y modes 2 and 3: the packed weights of co blocks [0, wSplit_) go into y, behind the image (2) or over it once
    // every AIC holds its bands in L1 (3); the co blocks beyond that and then the bias stay in the declared
    // workspace.  With every co block in y the bias follows the weights there and only the slots are declared.
    wSplit_ = (yMode_ >= 2) ? tilingData->tinyRowsPerTask : static_cast<int32_t>(coBlocks_);
    if (wSplit_ < 0 || wSplit_ > coBlocks_) {
        wSplit_ = static_cast<int32_t>(coBlocks_);
    }
    GM_ADDR w2WsPtr = nullptr;
    if (yMode_ >= 2) {
        wWsPtr = y + ((yMode_ == 2) ? static_cast<uint64_t>(wsXTotalElems_) * sizeof(T) : 0ULL);
        if (wSplit_ < coBlocks_) {
            w2WsPtr = userWs;
            biasWsPtr = w2WsPtr + static_cast<uint64_t>(coBlocks_ - wSplit_) * static_cast<uint64_t>(wsWPerCoBlkElems_) * sizeof(T);
            yWsPtr = biasWsPtr + wsBiasTotal * sizeof(float);
        } else {
            biasWsPtr = wWsPtr + wsWTotal * sizeof(T);
            yWsPtr = userWs;
        }
    }
    wsWGm_.SetGlobalBuffer(
        reinterpret_cast<__gm__ T*>(wWsPtr),
        static_cast<uint64_t>(wSplit_) * static_cast<uint64_t>(wsWPerCoBlkElems_));
    if (w2WsPtr != nullptr) {
        wsWGm2_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T*>(w2WsPtr),
            static_cast<uint64_t>(coBlocks_ - wSplit_) * static_cast<uint64_t>(wsWPerCoBlkElems_));
    }
    wsXGm_.SetGlobalBuffer(
        reinterpret_cast<__gm__ T*>((yMode_ != 0) ? y : userWs), static_cast<uint64_t>(wsXTotalElems_));
    if (hasBias_ != 0) {
        wsBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(biasWsPtr), wsBiasTotal);
    }
    wsYGm_.SetGlobalBuffer(
        reinterpret_cast<__gm__ T*>(yWsPtr),
        static_cast<uint64_t>(usedCoreNum_) * 2ULL * static_cast<uint64_t>(wsYSlotElems_));

    if ASCEND_IS_AIC {
        aicId_ = static_cast<int64_t>(GetBlockIdx());
        subId_ = 0;
    }
    if ASCEND_IS_AIV {
        aicId_ = static_cast<int64_t>(GetBlockIdx()) / 2;
        subId_ = static_cast<int64_t>(GetSubBlockIdx());
    }
    if (aicId_ < usedCoreNum_) {
        const int64_t tilesPerAic = totalTiles_ / usedCoreNum_;
        const int64_t remTiles = totalTiles_ % usedCoreNum_;
        tileBegin_ = aicId_ * tilesPerAic + (aicId_ < remTiles ? aicId_ : remTiles);
        tileEnd_ = tileBegin_ + tilesPerAic + (aicId_ < remTiles ? 1 : 0);
        if (yMode_ != 0) {
            // tileOrder 1: the bands (n, qh block) are the outer index, coBlocks tiles per band
            bandBegin_ = tileBegin_ / coBlocks_;
            bandCnt_ = (tileEnd_ - 1) / coBlocks_ - bandBegin_ + 1;
        }
        if (yMode_ >= 2) {
            // the packed weights of every co block in this core's tile range are read into L1 once (tile order 1)
            for (int64_t t = tileBegin_; t < tileEnd_ && wbCnt_ < 16; ++t) {
                const int64_t cb = t % coBlocks_;
                int32_t j = 0;
                while (j < wbCnt_ && wbCoBlk_[j] != cb) {
                    ++j;
                }
                if (j == wbCnt_) {
                    wbCoBlk_[wbCnt_++] = cb;
                }
            }
        }
    }

    if (aicId_ >= usedCoreNum_) {
        return;
    }

    if ASCEND_IS_AIC {
        const int64_t kBase = static_cast<int64_t>(k1Base_) * C0;
        pipe_.InitBuffer(
            qA1_, 1,
            static_cast<uint32_t>(static_cast<int64_t>((yMode_ != 0) ? bandCnt_ * c1Total_ : c1L1_) *
                                  static_cast<int64_t>(ihLoadMax_) * wIn_ * C0 * sizeof(T)));
        pipe_.InitBuffer(
            qB1_, 1,
            static_cast<uint32_t>(((yMode_ >= 2) ? static_cast<int64_t>(wbCnt_) * wsWPerCoBlkElems_
                                                : static_cast<int64_t>(k1L1_) * nPadMax_ * C0) *
                                  static_cast<int64_t>(sizeof(T))));
        pipe_.InitBuffer(
            qA2_, BUFFER_NUM,
            static_cast<uint32_t>(static_cast<int64_t>(mBase_) * kBase * sizeof(T)));
        pipe_.InitBuffer(
            qB2_, BUFFER_NUM,
            static_cast<uint32_t>(kBase * nPadMax_ * sizeof(T)));
        pipe_.InitBuffer(
            qCO1_, BUFFER_NUM,
            static_cast<uint32_t>(static_cast<int64_t>(mBase_) * nPadMax_ * sizeof(float)));
        if (hasBias_ != 0) {
            pipe_.InitBuffer(qBiasC1_, (yMode_ >= 2) ? static_cast<uint32_t>(wbCnt_) : 1U, 1024U);
            pipe_.InitBuffer(qBiasC2_, 1, 1024U);
        }
    }
    if ASCEND_IS_AIV {
        pipe_.InitBuffer(inQueue_, BUFFER_NUM, 16384U);
        pipe_.InitBuffer(outQueue_, BUFFER_NUM, 16384U);
        pipe_.InitBuffer(tmpHalfBuf_, 16384U);
        if constexpr (sizeof(T) == 4) {
            pipe_.InitBuffer(fp32TransOffBuf_, 16384U);
        }
        if (stride_ > 1) {
            const int64_t yPhaseSlack = CeilAlign(qW_, ALIGN_ELEMS) + 32;
            const int64_t yPhasePlanes = fusePh2_ ? s2_ : stride_;
            const uint32_t yPhaseBytes =
                static_cast<uint32_t>((yPhasePlanes * 16 * static_cast<int64_t>(mBase_) + yPhaseSlack) * sizeof(T));
            pipe_.InitBuffer(yPhaseBuf_, yPhaseBytes);
            const uint32_t offBytes = static_cast<uint32_t>(
                offChBatch_ * (fusePh2_ ? (2 * fuseQhBatch_ * wOut_) : wOutPad_) * sizeof(uint32_t));
            pipe_.InitBuffer(offBuf_, offBytes);
            if ((qW_ % 16) != 0 || (mBase_ % qW_) != 0) {
                pipe_.InitBuffer(partOffBuf_, offBytes);
            }
            InitPolyphaseOffsets();
        }
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::InitPolyphaseOffsets()
{
    LocalTensor<int32_t> offInt = offBuf_.Get<int32_t>();
    const int64_t pwStep = 16 * static_cast<int64_t>(mBase_);
    for (int64_t ow = 0; ow < wOut_; ++ow) {
        const int64_t sum = ow + padding_;
        const int64_t qw = FloorDiv(sum, stride_);
        const int64_t pw = sum - qw * stride_;
        const int64_t qw0 = qw - qwMin_;
        offInt.SetValue(
            static_cast<int32_t>(ow),
            static_cast<int32_t>((pw * pwStep + qw0) * static_cast<int64_t>(sizeof(T))));
    }
    for (int64_t ow = wOut_; ow < wOutPad_; ++ow) {
        offInt.SetValue(static_cast<int32_t>(ow), 0);
    }
    PipeBarrier<PIPE_ALL>();
    if (fusePh2_) {
        const int32_t ph1Delta = static_cast<int32_t>(2 * pwStep * static_cast<int64_t>(sizeof(T)));
        Adds(offInt[wOut_], offInt[0], ph1Delta, static_cast<int32_t>(wOut_));
        PipeBarrier<PIPE_V>();
        const int64_t rowPair = 2 * wOut_;
        const int64_t fuseUnit = fuseQhBatch_ * rowPair;
        if (fuseQhBatch_ > 1) {
            const int32_t qhDelta = static_cast<int32_t>(qW_ * static_cast<int64_t>(sizeof(T)));
            for (int64_t q = 1; q < fuseQhBatch_; ++q) {
                Adds(
                    offInt[q * rowPair], offInt[0],
                    static_cast<int32_t>(q) * qhDelta, static_cast<int32_t>(rowPair));
            }
            PipeBarrier<PIPE_V>();
        }
        if (offChBatch_ > 1) {
            const int32_t chDelta = static_cast<int32_t>(static_cast<int64_t>(mBase_) * sizeof(T));
            for (int64_t c0 = 1; c0 < offChBatch_; ++c0) {
                Adds(
                    offInt[c0 * fuseUnit], offInt[0],
                    static_cast<int32_t>(c0) * chDelta, static_cast<int32_t>(fuseUnit));
            }
            PipeBarrier<PIPE_V>();
        }
    } else if (offChBatch_ > 1) {
        const int32_t chDelta = static_cast<int32_t>(static_cast<int64_t>(mBase_) * sizeof(T));
        for (int64_t c0 = 1; c0 < offChBatch_; ++c0) {
            Adds(
                offInt[c0 * wOutPad_], offInt[0],
                static_cast<int32_t>(c0) * chDelta, static_cast<int32_t>(wOutPad_));
        }
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::BuildFp32TransposeOff(
    int64_t rows, int64_t cols, int64_t rowStride)
{
    if constexpr (sizeof(T) != 4) {
        return;
    } else {
        // Transpose [rows=8, rowStride] -> [cols, 8] (byte offsets into src)
        PipeBarrier<PIPE_ALL>();
        LocalTensor<int32_t> offInt = fp32TransOffBuf_.Get<int32_t>();
        for (int64_t r = 0; r < rows; ++r) {
            offInt.SetValue(
                static_cast<int32_t>(r),
                static_cast<int32_t>(r * rowStride * static_cast<int64_t>(sizeof(float))));
        }
        PipeBarrier<PIPE_ALL>();
        const int64_t total = cols * rows;
        int64_t filled = rows;
        while (filled < total) {
            const int64_t rem = total - filled;
            const int64_t chunk = (rem < filled) ? rem : filled;
            const int32_t delta = static_cast<int32_t>((filled / rows) * static_cast<int64_t>(sizeof(float)));
            Adds(offInt[filled], offInt[0], delta, static_cast<int32_t>(chunk));
            PipeBarrier<PIPE_V>();
            filled += chunk;
        }
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::BuildFp32EmitTransOff()
{
    if constexpr (sizeof(T) != 4) {
        return;
    } else {
        // Transpose [mBase_, 16] -> [16, mBase_] (byte offsets into [mPad, 16] float src)
        PipeBarrier<PIPE_ALL>();
        LocalTensor<int32_t> offInt = fp32TransOffBuf_.Get<int32_t>();
        for (int64_t p = 0; p < 8; ++p) {
            offInt.SetValue(static_cast<int32_t>(p), static_cast<int32_t>(p * 16 * 4));
        }
        PipeBarrier<PIPE_ALL>();
        int64_t filled = 8;
        while (filled < mBase_) {
            const int64_t rem = mBase_ - filled;
            const int64_t chunk = (rem < filled) ? rem : filled;
            Adds(offInt[filled], offInt[0], static_cast<int32_t>(filled * 16 * 4), static_cast<int32_t>(chunk));
            PipeBarrier<PIPE_V>();
            filled += chunk;
        }
        for (int64_t c0 = 1; c0 < 16; ++c0) {
            Adds(offInt[c0 * mBase_], offInt[0], static_cast<int32_t>(c0 * 4), static_cast<int32_t>(mBase_));
        }
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::DecodeTile(
    int64_t tileIdx, int64_t& nIdx, int64_t& coBlk, int64_t& coStart, int64_t& coCnt,
    int64_t& qhStart, int64_t& qhCnt, int64_t& ihStart, int64_t& ihEnd)
{
    int64_t qhBlk = 0;
    if (tileOrder_ == 0) {
        const int64_t perCo = n_ * qhBlocks_;
        coBlk = tileIdx / perCo;
        const int64_t rem = tileIdx % perCo;
        nIdx = rem / qhBlocks_;
        qhBlk = rem % qhBlocks_;
    } else {
        const int64_t remBatch = tileIdx % (qhBlocks_ * coBlocks_);
        nIdx = tileIdx / (qhBlocks_ * coBlocks_);
        qhBlk = remBatch / coBlocks_;
        coBlk = remBatch % coBlocks_;
    }

    coStart = coBlk * static_cast<int64_t>(coTile_);
    coCnt = cOut_ - coStart;
    if (coCnt > coTile_) {
        coCnt = coTile_;
    }

    qhStart = qhBlk * static_cast<int64_t>(qhTile_);
    qhCnt = qH_ - qhStart;
    if (qhCnt > qhTile_) {
        qhCnt = qhTile_;
    }

    ihStart = qhStart - padTopEff_;
    if (ihStart < 0) {
        ihStart = 0;
    }
    ihEnd = qhStart + qhCnt - padTopEff_ + (kHEff_ - 1) * effDil_;
    if (ihEnd > hIn_) {
        ihEnd = hIn_;
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::IssuePackXTask(
    int64_t task, int64_t numHwBlks, int64_t hwTotal)
{
    const int64_t hwBlk = task % numHwBlks;
    const int64_t nc1 = task / numHwBlks;
    const int64_t c1 = nc1 % c1Total_;
    const int64_t nIdx = nc1 / c1Total_;

    const int64_t hwOff = hwBlk * PACK_X_CHUNK;
    int64_t hwCur = hwTotal - hwOff;
    if (hwCur > PACK_X_CHUNK) {
        hwCur = PACK_X_CHUNK;
    }
    const int64_t c0Valid = ((cIn_ - c1 * C0) < C0) ? (cIn_ - c1 * C0) : C0;
    const int64_t srcBase = nIdx * xBatchStride_ + c1 * C0 * xChannelStride_ + hwOff;

    LocalTensor<T> ubIn = inQueue_.AllocTensor<T>();
    DataCopyExtParams copyInParams{
        static_cast<uint16_t>(c0Valid),
        static_cast<uint32_t>(hwCur * static_cast<int64_t>(sizeof(T))),
        static_cast<uint32_t>((xChannelStride_ - hwCur) * static_cast<int64_t>(sizeof(T))),
        0, 0};
    DataCopyPadExtParams<T> padInParams{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(ubIn, xGm_[srcBase], copyInParams, padInParams);
    inQueue_.EnQue(ubIn);
}

template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::PackWsXGlobal()
{
    const int64_t hwTotal = hIn_ * wIn_;
    const int64_t numHwBlks = CeilDiv(hwTotal, PACK_X_CHUNK);
    const int64_t totalTasks = n_ * c1Total_ * numHwBlks;
    const int64_t globalAiv = aicId_ * 2 + subId_;
    const int64_t totalAivs = static_cast<int64_t>(usedCoreNum_) * 2;
    const int64_t wsSliceElems = wsHStride_ * wIn_ * C0;
    int64_t cachedPackXHw = -1;

    if (globalAiv < totalTasks) {
        IssuePackXTask(globalAiv, numHwBlks, hwTotal);
    }

    for (int64_t task = globalAiv; task < totalTasks; task += totalAivs) {
        if (task + totalAivs < totalTasks) {
            IssuePackXTask(task + totalAivs, numHwBlks, hwTotal);
        }

        const int64_t hwBlk = task % numHwBlks;
        const int64_t nc1 = task / numHwBlks;
        const int64_t c1 = nc1 % c1Total_;
        const int64_t nIdx = nc1 / c1Total_;

        const int64_t hwOff = hwBlk * PACK_X_CHUNK;
        int64_t hwCur = hwTotal - hwOff;
        if (hwCur > PACK_X_CHUNK) {
            hwCur = PACK_X_CHUNK;
        }
        const int64_t hwPad = CeilAlign(hwCur, ALIGN_ELEMS);
        const int64_t c0Valid = ((cIn_ - c1 * C0) < C0) ? (cIn_ - c1 * C0) : C0;

        LocalTensor<T> ubInReady = inQueue_.DeQue<T>();
        if (c0Valid < C0) {
            Duplicate(
                ubInReady[c0Valid * hwPad], static_cast<T>(0),
                static_cast<int32_t>((C0 - c0Valid) * hwPad));
            PipeBarrier<PIPE_V>();
        }

        LocalTensor<T> ubOut = outQueue_.AllocTensor<T>();
        if constexpr (sizeof(T) == 2) {
            const uint8_t rep = static_cast<uint8_t>(hwPad >> 4);
            uint64_t srcList[16];
            uint64_t dstList[16];
            for (int32_t i = 0; i < 16; ++i) {
                srcList[i] = reinterpret_cast<uint64_t>(ubInReady[i * hwPad].GetPhyAddr());
                dstList[i] = reinterpret_cast<uint64_t>(ubOut[i * 16].GetPhyAddr());
            }
            TransDataTo5HDParams tdParams{};
            tdParams.dstHighHalf = false;
            tdParams.srcHighHalf = false;
            tdParams.repeatTimes = rep;
            tdParams.srcRepStride = (rep == 1) ? 0 : 1;
            tdParams.dstRepStride = (rep == 1) ? 0 : 16;
            TransDataTo5HD<half>(dstList, srcList, tdParams);
        } else {
            if (hwCur != cachedPackXHw) {
                BuildFp32TransposeOff(8, hwCur, hwPad);
                cachedPackXHw = hwCur;
            }
            LocalTensor<uint32_t> off = fp32TransOffBuf_.Get<uint32_t>();
            Gather(ubOut, ubInReady, off, 0U, static_cast<uint32_t>(hwCur * C0));
        }
        PipeBarrier<PIPE_V>();
        outQueue_.EnQue(ubOut);
        inQueue_.FreeTensor(ubInReady);

        LocalTensor<T> ubOutReady = outQueue_.DeQue<T>();
        const int64_t dstSliceBase = (nIdx * c1Total_ + c1) * wsSliceElems;
        DataCopy(wsXGm_[dstSliceBase + hwOff * C0], ubOutReady, static_cast<uint32_t>(hwCur * C0));
        outQueue_.FreeTensor(ubOutReady);

        if (extraZeroRows_ > 0 && hwBlk == numHwBlks - 1) {
            int64_t zeroRem = extraZeroRows_ * wIn_ * C0;
            int64_t zeroOff = dstSliceBase + hwTotal * C0;
            while (zeroRem > 0) {
                int64_t curZ = (zeroRem > MAX_OUT_ELEMS) ? MAX_OUT_ELEMS : zeroRem;
                LocalTensor<T> zBuf = outQueue_.AllocTensor<T>();
                Duplicate(zBuf, static_cast<T>(0), static_cast<int32_t>(curZ));
                PipeBarrier<PIPE_V>();
                outQueue_.EnQue(zBuf);
                LocalTensor<T> zReady = outQueue_.DeQue<T>();
                DataCopy(wsXGm_[zeroOff], zReady, static_cast<uint32_t>(curZ));
                outQueue_.FreeTensor(zReady);
                zeroOff += curZ;
                zeroRem -= curZ;
            }
        }
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::PackWsWGlobal()
{
    const int64_t n1CoTotal = CeilDiv(cOut_, 16);
    const int64_t totalTasks = c1Total_ * n1CoTotal;
    const int64_t globalAiv = aicId_ * 2 + subId_;
    const int64_t totalAivs = static_cast<int64_t>(usedCoreNum_) * 2;
    const int64_t KSIZE = kH_ * kW_;
    const int64_t maxKChunk = 32 / s2_;
    int64_t cachedPackWRowStride = -1;

    for (int64_t task = globalAiv; task < totalTasks; task += totalAivs) {
        const int64_t c1 = task / n1CoTotal;
        const int64_t n1CoGlobal = task % n1CoTotal;
        const int64_t coBlk = n1CoGlobal / n1CoPerTile_;
        const int64_t n1CoLocal = n1CoGlobal % n1CoPerTile_;
        const int64_t coBlkStart = coBlk * static_cast<int64_t>(coTile_);
        int64_t coBlkCnt = cOut_ - coBlkStart;
        if (coBlkCnt > coTile_) {
            coBlkCnt = coTile_;
        }
        const int64_t n1CoCur = CeilDiv(coBlkCnt, 16);
        const int64_t n1Cur = n1CoCur * s2_;
        const int64_t wsWCoBase = coBlk * wsWPerCoBlkElems_;
        GlobalTensor<T> wsWDst = wsWGm_;
        int64_t wsWDstBase = 0;
        if (coBlk >= wSplit_) {
            wsWDst = wsWGm2_;
            wsWDstBase = static_cast<int64_t>(wSplit_) * wsWPerCoBlkElems_;
        }

        const int64_t coBase = n1CoGlobal * 16;
        const int64_t c0Valid = ((cIn_ - c1 * C0) < C0) ? (cIn_ - c1 * C0) : C0;
        const int64_t n0Valid = ((cOut_ - coBase) < 16) ? (cOut_ - coBase) : 16;
        const int64_t n0Step = (KSIZE <= 32) ? 16 : 8;

        for (int64_t n0Off = 0; n0Off < 16; n0Off += n0Step) {
            int64_t n0Cur = n0Valid - n0Off;
            if (n0Cur > n0Step) {
                n0Cur = n0Step;
            }
            if (n0Cur < 0) {
                n0Cur = 0;
            }
            LocalTensor<T> ubTrans = tmpHalfBuf_.Get<T>();
            if (n0Cur > 0) {
                const int64_t rowStride = CeilAlign(n0Cur * KSIZE, ALIGN_ELEMS);
                const int64_t wSrcBase = (c1 * C0) * wCinStride_ + (coBase + n0Off) * KSIZE;

                LocalTensor<T> ubIn = inQueue_.AllocTensor<T>();
                DataCopyExtParams copyInParams{
                    static_cast<uint16_t>(c0Valid),
                    static_cast<uint32_t>(n0Cur * KSIZE * static_cast<int64_t>(sizeof(T))),
                    static_cast<uint32_t>((cOut_ - n0Cur) * KSIZE * static_cast<int64_t>(sizeof(T))),
                    0, 0};
                DataCopyPadExtParams<T> padInParams{false, 0, 0, static_cast<T>(0)};
                DataCopyPad(ubIn, wGm_[wSrcBase], copyInParams, padInParams);
                inQueue_.EnQue(ubIn);

                LocalTensor<T> ubInReady = inQueue_.DeQue<T>();
                if (c0Valid < C0) {
                    Duplicate(
                        ubInReady[c0Valid * rowStride], static_cast<T>(0),
                        static_cast<int32_t>((C0 - c0Valid) * rowStride));
                    PipeBarrier<PIPE_V>();
                }

                // Transpose [C0, rowStride] -> ubTrans[rowStride, C0] so c0 is innermost contiguous (32B)
                if constexpr (sizeof(T) == 2) {
                    const uint8_t rep = static_cast<uint8_t>(rowStride >> 4);
                    uint64_t srcList[16];
                    uint64_t dstList[16];
                    for (int32_t i = 0; i < 16; ++i) {
                        srcList[i] = reinterpret_cast<uint64_t>(ubInReady[i * rowStride].GetPhyAddr());
                        dstList[i] = reinterpret_cast<uint64_t>(ubTrans[i * 16].GetPhyAddr());
                    }
                    TransDataTo5HDParams tdParams{};
                    tdParams.dstHighHalf = false;
                    tdParams.srcHighHalf = false;
                    tdParams.repeatTimes = rep;
                    tdParams.srcRepStride = (rep == 1) ? 0 : 1;
                    tdParams.dstRepStride = (rep == 1) ? 0 : 16;
                    TransDataTo5HD<half>(dstList, srcList, tdParams);
                } else {
                    if (rowStride != cachedPackWRowStride) {
                        BuildFp32TransposeOff(8, rowStride, rowStride);
                        cachedPackWRowStride = rowStride;
                    }
                    LocalTensor<uint32_t> off = fp32TransOffBuf_.Get<uint32_t>();
                    Gather(ubTrans, ubInReady, off, 0U, static_cast<uint32_t>(rowStride * C0));
                }
                PipeBarrier<PIPE_V>();
                inQueue_.FreeTensor(ubInReady);
            }

            const int64_t blkElems = n0Step * C0;
            for (int64_t kStart = 0; kStart < kEffSize_; kStart += maxKChunk) {
                int64_t kChunk = kEffSize_ - kStart;
                if (kChunk > maxKChunk) {
                    kChunk = maxKChunk;
                }
                const int64_t outElems = kChunk * s2_ * blkElems;
                LocalTensor<T> ubOut = outQueue_.AllocTensor<T>();
                Duplicate(ubOut, static_cast<T>(0), static_cast<int32_t>(outElems));
                PipeBarrier<PIPE_V>();

                if (n0Cur > 0) {
                    const DataCopyParams ubCopyParams{
                        static_cast<uint16_t>(n0Cur), 1, static_cast<uint16_t>(KSIZE - 1), 0};
                    for (int64_t kRel = 0; kRel < kChunk; ++kRel) {
                        const int64_t kEffIdx = kStart + kRel;
                        const int64_t fh = kEffIdx / kWEff_;
                        const int64_t fw = kEffIdx % kWEff_;
                        const int64_t dh = kHEff_ - 1 - fh;
                        const int64_t dw = kWEff_ - 1 - fw;
                        for (int64_t ph = 0; ph < stride_; ++ph) {
                            const int64_t kh = dh * stride_ + ph;
                            if (kh >= kH_) {
                                continue;
                            }
                            for (int64_t pw = 0; pw < stride_; ++pw) {
                                const int64_t kw = dw * stride_ + pw;
                                if (kw >= kW_) {
                                    continue;
                                }
                                const int64_t tap = kh * kW_ + kw;
                                const int64_t dstBlk = kRel * s2_ + ph * stride_ + pw;
                                DataCopy(ubOut[dstBlk * blkElems], ubTrans[tap * C0], ubCopyParams);
                            }
                        }
                    }
                }
                PipeBarrier<PIPE_V>();
                outQueue_.EnQue(ubOut);

                LocalTensor<T> ubOutReady = outQueue_.DeQue<T>();
                if (n0Step == 16) {
                    const int64_t dstGmOff = wsWCoBase + ((c1 * kEffSize_ + kStart) * n1Cur + n1CoLocal * s2_) * FRAC_ELEMS;
                    DataCopyParams gmParams{
                        static_cast<uint16_t>(kChunk),
                        static_cast<uint16_t>(s2_ * 16),
                        0,
                        static_cast<uint16_t>((n1Cur - s2_) * 16)};
                    DataCopy(wsWDst[dstGmOff - wsWDstBase], ubOutReady, gmParams);
                } else {
                    const DataCopyParams gmHalfParams{static_cast<uint16_t>(s2_), 8, 0, 8};
                    for (int64_t kRel = 0; kRel < kChunk; ++kRel) {
                        const int64_t dstGmOff =
                            wsWCoBase + ((c1 * kEffSize_ + kStart + kRel) * n1Cur + n1CoLocal * s2_) * FRAC_ELEMS +
                            n0Off * C0;
                        DataCopy(wsWDst[dstGmOff - wsWDstBase], ubOutReady[kRel * s2_ * blkElems], gmHalfParams);
                    }
                }
                outQueue_.FreeTensor(ubOutReady);
            }
        }
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::PackWsBiasGlobal()
{
    if (hasBias_ == 0) {
        return;
    }
    const int64_t globalAiv = aicId_ * 2 + subId_;
    const int64_t totalAivs = static_cast<int64_t>(usedCoreNum_) * 2;
    for (int64_t coBlk = globalAiv; coBlk < coBlocks_; coBlk += totalAivs) {
        const int64_t coStart = coBlk * static_cast<int64_t>(coTile_);
        int64_t coCnt = cOut_ - coStart;
        if (coCnt > coTile_) {
            coCnt = coTile_;
        }
        const int64_t n1CoCur = CeilDiv(coCnt, 16);
        const int64_t coPad16 = n1CoCur * 16;
        const int64_t nPadCur = n1CoCur * s2_ * 16;

        LocalTensor<float> ubIn = inQueue_.AllocTensor<float>();
        if (coPad16 > coCnt) {
            Duplicate(ubIn, 0.0f, static_cast<int32_t>(coPad16));
            PipeBarrier<PIPE_ALL>();
        }
        DataCopyExtParams copyInParams{
            1, static_cast<uint32_t>(coCnt * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
        DataCopyPadExtParams<float> padInParams{false, 0, 0, 0.0f};
        DataCopyPad(ubIn, bGm_[coStart], copyInParams, padInParams);
        inQueue_.EnQue(ubIn);

        LocalTensor<float> ubInReady = inQueue_.DeQue<float>();
        LocalTensor<float> ubOut = outQueue_.AllocTensor<float>();
        if (s2_ == 1) {
            DataCopy(ubOut, ubInReady, static_cast<uint32_t>(coPad16));
        } else {
            for (int64_t g = 0; g < n1CoCur; ++g) {
                for (int64_t p = 0; p < s2_; ++p) {
                    DataCopy(ubOut[(g * s2_ + p) * 16], ubInReady[g * 16], 16U);
                }
            }
        }
        PipeBarrier<PIPE_V>();
        inQueue_.FreeTensor(ubInReady);
        outQueue_.EnQue(ubOut);

        LocalTensor<float> ubOutReady = outQueue_.DeQue<float>();
        DataCopy(wsBiasGm_[coBlk * wsBiasPerCoBlkElems_], ubOutReady, static_cast<uint32_t>(nPadCur));
        outQueue_.FreeTensor(ubOutReady);
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::LoadL1AChunk(
    LocalTensor<T>& aBuf, int64_t nIdx, int64_t ihStart, int64_t ihLoadCnt,
    int64_t c1Start, int64_t c1Cur, int64_t wsSliceElems)
{
    const int64_t srcBase = (nIdx * c1Total_ + c1Start) * wsSliceElems + ihStart * wIn_ * C0;
    const int64_t blockLen32B = ihLoadCnt * wIn_;
    const int64_t srcGap32B = (wsHStride_ - ihLoadCnt) * wIn_;
    if (srcGap32B == 0) {
        DataCopy(aBuf, wsXGm_[srcBase], static_cast<uint32_t>(c1Cur * ihLoadCnt * wIn_ * C0));
    } else if (srcGap32B <= 65535 && blockLen32B <= 65535) {
        DataCopyParams dcParams{
            static_cast<uint16_t>(c1Cur),
            static_cast<uint16_t>(blockLen32B),
            static_cast<uint16_t>(srcGap32B),
            0};
        DataCopy(aBuf, wsXGm_[srcBase], dcParams);
    } else {
        for (int64_t c = 0; c < c1Cur; ++c) {
            DataCopy(
                aBuf[c * ihLoadCnt * wIn_ * C0],
                wsXGm_[srcBase + c * wsSliceElems],
                static_cast<uint32_t>(ihLoadCnt * wIn_ * C0));
        }
    }
}

// y mode: rows [ihStart, ihStart + ihLoadCnt) of every channel block of image nIdx from the x image in y
// into one compact L1 slice [c1][ihLoadCnt][wIn][C0] (the layout LoadL1AChunk produces for a full set of
// channel blocks).
template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::LoadL1YBand(
    const LocalTensor<T>& dst, int64_t nIdx, int64_t ihStart, int64_t ihLoadCnt)
{
    const int64_t wsSliceElems = wsHStride_ * wIn_ * C0;
    const int64_t srcBase = (nIdx * c1Total_) * wsSliceElems + ihStart * wIn_ * C0;
    const int64_t blockLen32B = ihLoadCnt * wIn_ * C0 * static_cast<int64_t>(sizeof(T)) / 32;
    const int64_t srcGap32B = (wsHStride_ - ihLoadCnt) * wIn_ * C0 * static_cast<int64_t>(sizeof(T)) / 32;
    if (srcGap32B == 0) {
        DataCopy(dst, wsXGm_[srcBase], static_cast<uint32_t>(c1Total_ * ihLoadCnt * wIn_ * C0));
    } else {
        DataCopyParams dcParams{
            static_cast<uint16_t>(c1Total_),
            static_cast<uint16_t>(blockLen32B),
            static_cast<uint16_t>(srcGap32B),
            0};
        DataCopy(dst, wsXGm_[srcBase], dcParams);
    }
}

template <typename T>
__aicore__ inline int32_t ConvTranspose2DDirectConv<T>::WbIndexOf(int64_t coBlk) const
{
    for (int32_t j = 0; j < wbCnt_; ++j) {
        if (wbCoBlk_[j] == coBlk) {
            return j;
        }
    }
    return 0;
}

// y modes 2 and 3: the packed weights of this AIC's co blocks go into L1 once and stay there; the bias vectors too.
template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::LoadL1WeightsAll(
    LocalTensor<T>& l1bBase, LocalTensor<float>* c1BiasAll)
{
    l1bBase = qB1_.AllocTensor<T>();
    for (int32_t i = 0; i < wbCnt_; ++i) {
        const int64_t cb = wbCoBlk_[i];
        GlobalTensor<T> src = wsWGm_;
        int64_t cbRel = cb;
        if (cb >= wSplit_) {
            src = wsWGm2_;
            cbRel = cb - wSplit_;
        }
        DataCopy(
            l1bBase[static_cast<int64_t>(i) * wsWPerCoBlkElems_], src[cbRel * wsWPerCoBlkElems_],
            static_cast<uint32_t>(wsWPerCoBlkElems_));
    }
    qB1_.EnQue(l1bBase);
    l1bBase = qB1_.DeQue<T>();
    if (hasBias_ != 0) {
        for (int32_t i = 0; i < wbCnt_; ++i) {
            int64_t coCnt = cOut_ - wbCoBlk_[i] * static_cast<int64_t>(coTile_);
            if (coCnt > coTile_) {
                coCnt = coTile_;
            }
            const int64_t nPadCur = CeilDiv(coCnt, 16) * s2_ * 16;
            LocalTensor<float> cb = qBiasC1_.AllocTensor<float>();
            DataCopy(cb, wsBiasGm_[wbCoBlk_[i] * wsBiasPerCoBlkElems_], static_cast<uint32_t>(nPadCur));
            c1BiasAll[i] = cb;
        }
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::ProcessAic()
{
    if constexpr (sizeof(T) == 4) {
        SetHF32Mode(false);
    }

    constexpr uint16_t FLAG_Y_READY[2] = {FLAG_Y_READY_0, FLAG_Y_READY_1};
    constexpr uint16_t FLAG_Y_DONE[2] = {FLAG_Y_DONE_0, FLAG_Y_DONE_1};

    if (yMode_ == 1) {
        // the AIVs' weight pack is the first store into the declared workspace: it may start once every cube core
        // is past the launch-time clear, i.e. once this block's AIC is here and all AIVs have seen theirs
        CrossCoreSetFlag<CROSS_MODE_BLOCK, PIPE_MTE2>(FLAG_AIC_UP);
    }
    // Wait ONCE for global collaborative PackWsXGlobal + PackWsWGlobal across all AIVs
    CrossCoreWaitFlag(FLAG_IN_READY);

    LocalTensor<T> l1Base;
    LocalTensor<T> l1bBase;
    LocalTensor<float> c1BiasAll[16];
    if (yMode_ != 0) {
        // The x image sits in y and every tile's emit overwrites y: hold the rows of every band of this
        // AIC in L1 and let nobody write y before all AICs are done (second barrier).
        l1Base = qA1_.AllocTensor<T>();
        for (int64_t band = bandBegin_; band < bandBegin_ + bandCnt_; ++band) {
            const int64_t nIdx = band / qhBlocks_;
            const int64_t qhStart = (band % qhBlocks_) * static_cast<int64_t>(qhTile_);
            int64_t qhCnt = qH_ - qhStart;
            if (qhCnt > qhTile_) {
                qhCnt = qhTile_;
            }
            int64_t ihStart = qhStart - padTopEff_;
            if (ihStart < 0) {
                ihStart = 0;
            }
            int64_t ihEnd = qhStart + qhCnt - padTopEff_ + (kHEff_ - 1) * effDil_;
            if (ihEnd > hIn_) {
                ihEnd = hIn_;
            }
            const int64_t ihRealCnt = ihEnd - ihStart;
            const int64_t mTotal = qhCnt * qW_;
            const int64_t extraPadBottom = CeilDiv(CeilAlign(mTotal, 16), qW_) - qhCnt;
            LoadL1YBand(
                l1Base[(band - bandBegin_) * l1SliceElems_], nIdx, ihStart, ihRealCnt + extraPadBottom);
        }
        qA1_.EnQue(l1Base);
        l1Base = qA1_.DeQue<T>();
        if (yMode_ == 2) {
            LoadL1WeightsAll(l1bBase, c1BiasAll);
        }
        CrossCoreSetFlag<CROSS_MODE_BLOCK, PIPE_MTE2>(FLAG_L1_DONE);
        CrossCoreWaitFlag(FLAG_L1_GO);
        if (yMode_ == 3) {
            // every AIC holds the image: the AIVs pack the weights over it and every AIC reads them before an emit
            CrossCoreWaitFlag(FLAG_W_READY);
            LoadL1WeightsAll(l1bBase, c1BiasAll);
            CrossCoreSetFlag<CROSS_MODE_BLOCK, PIPE_MTE2>(FLAG_WL_DONE);
            CrossCoreWaitFlag(FLAG_WL_GO);
        }
    }
    if (yMode_ >= 2 && WS_READY_AIC_CYCLES > 0) {
        // diagnostic: the first slot store (Fixpipe) behind a time wait.  Not needed: FLAG_L1_GO is behind the
        // L1 fill of every cube core, so every launch-time clear of the workspace front is over
        while (GetSystemCycle() - tEntry_ < WS_READY_AIC_CYCLES) {
        }
    }

    const int64_t wsYBase = aicId_ * 2 * wsYSlotElems_;
    const int64_t wsSliceElems = wsHStride_ * wIn_ * C0;
    const bool l1aPreloadAll = (static_cast<int64_t>(c1L1_) >= c1Total_);
    const bool l1bPreloadAll = (yMode_ >= 2) || (static_cast<int64_t>(k1L1_) >= c1Total_ * kEffSize_);

    LoadData3DParamsV2<T> load3dParams{};
    load3dParams.l1W = static_cast<uint16_t>(wIn_);
    load3dParams.strideW = 1;
    load3dParams.strideH = 1;
    load3dParams.filterW = static_cast<uint8_t>(kWEff_);
    load3dParams.filterH = static_cast<uint8_t>(kHEff_);
    load3dParams.dilationFilterW = static_cast<uint8_t>(effDil_);
    load3dParams.dilationFilterH = static_cast<uint8_t>(effDil_);
    load3dParams.enTranspose = false;
    load3dParams.enSmallK = false;
    load3dParams.padValue = static_cast<T>(0);
    load3dParams.filterSizeW = false;
    load3dParams.filterSizeH = false;
    load3dParams.fMatrixCtrl = false;
    load3dParams.padList[0] = static_cast<uint8_t>(padLeftEff_);
    load3dParams.padList[1] = static_cast<uint8_t>(padRightEff_);

    LoadData2DParams load2dParams{};
    load2dParams.startIndex = 0;
    load2dParams.srcStride = 1;
    load2dParams.dstGap = 0;
    load2dParams.ifTranspose = false;
    load2dParams.sid = 0;
    load2dParams.addrMode = 0;

    MmadParams mmParams{};
    mmParams.cmatrixSource = false;
    mmParams.isBias = false;

    FixpipeParamsV220 fpParams{};
    fpParams.quantPre = QuantMode_t::NoQuant;
    fpParams.deqScalar = 0;
    fpParams.ndNum = 1;
    fpParams.srcNdStride = 0;
    fpParams.dstNdStride = 0;
    fpParams.reluEn = false;
    fpParams.unitFlag = 0;
    fpParams.isChannelSplit = false;

    LocalTensor<T> l1aPre;
    LocalTensor<T> l1bPre;
    LocalTensor<float> c2BiasPre;
    bool l1aValid = false;
    bool l1bValid = false;
    bool c2BiasValid = false;
    int64_t cachedN = -1;
    int64_t cachedIhStart = -1;
    int64_t cachedIhLoadCnt = -1;
    int64_t cachedCoBlk = -1;
    int64_t cachedBiasCoBlk = -1;
    int64_t globalMCount = 0;

    for (int64_t tileIdx = tileBegin_; tileIdx < tileEnd_; ++tileIdx) {
        int64_t nIdx = 0;
        int64_t coBlk = 0;
        int64_t coStart = 0;
        int64_t coCnt = 0;
        int64_t qhStart = 0;
        int64_t qhCnt = 0;
        int64_t ihStart = 0;
        int64_t ihEnd = 0;
        DecodeTile(tileIdx, nIdx, coBlk, coStart, coCnt, qhStart, qhCnt, ihStart, ihEnd);

        const int64_t ihRealCnt = ihEnd - ihStart;
        const int64_t mTotal = qhCnt * qW_;
        const int64_t extraPadBottom = CeilDiv(CeilAlign(mTotal, 16), qW_) - qhCnt;
        const int64_t ihLoadCnt = ihRealCnt + extraPadBottom;
        const int64_t n1Co = CeilDiv(coCnt, 16);
        const int64_t n1 = n1Co * s2_;
        const int64_t nPad = n1 * 16;
        const int64_t wsWCoBase = coBlk * wsWPerCoBlkElems_;

        const int64_t tilePadTop = padTopEff_ + ihStart - qhStart;
        int64_t basePadBottom = (qhCnt - 1) - tilePadTop + (kHEff_ - 1) * effDil_ - (ihRealCnt - 1);
        if (basePadBottom < 0) {
            basePadBottom = 0;
        }
        load3dParams.l1H = static_cast<uint16_t>(ihLoadCnt);
        load3dParams.padList[2] = static_cast<uint8_t>(tilePadTop);
        load3dParams.padList[3] = static_cast<uint8_t>(basePadBottom);
        mmParams.n = static_cast<uint16_t>(nPad);
        fpParams.nSize = static_cast<uint16_t>(nPad);

        if (l1aPreloadAll && yMode_ != 0) {
            const int64_t band = nIdx * qhBlocks_ + qhStart / static_cast<int64_t>(qhTile_);
            l1aPre = l1Base[(band - bandBegin_) * l1SliceElems_];
            l1aValid = true;
        } else if (l1aPreloadAll) {
            if (!l1aValid || nIdx != cachedN || ihStart != cachedIhStart || ihLoadCnt != cachedIhLoadCnt) {
                if (l1aValid) {
                    qA1_.FreeTensor(l1aPre);
                    l1aValid = false;
                }
                LocalTensor<T> aBuf = qA1_.AllocTensor<T>();
                LoadL1AChunk(aBuf, nIdx, ihStart, ihLoadCnt, 0, c1Total_, wsSliceElems);
                qA1_.EnQue(aBuf);
                l1aPre = qA1_.DeQue<T>();
                l1aValid = true;
                cachedN = nIdx;
                cachedIhStart = ihStart;
                cachedIhLoadCnt = ihLoadCnt;
            }
        }
        if (hasBias_ != 0) {
            if (!c2BiasValid || coBlk != cachedBiasCoBlk) {
                if (c2BiasValid) {
                    qBiasC2_.FreeTensor(c2BiasPre);
                    c2BiasValid = false;
                }
                LocalTensor<float> c2Bias = qBiasC2_.AllocTensor<float>();
                if (yMode_ >= 2) {
                    DataCopy(c2Bias, c1BiasAll[WbIndexOf(coBlk)], static_cast<uint32_t>(nPad));
                } else {
                    LocalTensor<float> c1Bias = qBiasC1_.AllocTensor<float>();
                    DataCopy(c1Bias, wsBiasGm_[coBlk * wsBiasPerCoBlkElems_], static_cast<uint32_t>(nPad));
                    qBiasC1_.EnQue(c1Bias);
                    LocalTensor<float> c1BiasReady = qBiasC1_.DeQue<float>();
                    DataCopy(c2Bias, c1BiasReady, static_cast<uint32_t>(nPad));
                    qBiasC1_.FreeTensor(c1BiasReady);
                }
                qBiasC2_.EnQue(c2Bias);
                c2BiasPre = qBiasC2_.DeQue<float>();
                c2BiasValid = true;
                cachedBiasCoBlk = coBlk;
            }
        }
        if (l1bPreloadAll) {
            if (!l1bValid || coBlk != cachedCoBlk) {
                if (l1bValid && yMode_ < 2) {
                    qB1_.FreeTensor(l1bPre);
                }
                if (yMode_ >= 2) {
                    l1bPre = l1bBase[WbIndexOf(coBlk) * wsWPerCoBlkElems_];
                } else {
                    LocalTensor<T> bBuf = qB1_.AllocTensor<T>();
                    DataCopy(bBuf, wsWGm_[wsWCoBase], static_cast<uint32_t>(c1Total_ * kEffSize_ * nPad * C0));
                    qB1_.EnQue(bBuf);
                    l1bPre = qB1_.DeQue<T>();
                }
                l1bValid = true;
                cachedCoBlk = coBlk;
            }
        }

        const int64_t numMChunks = CeilDiv(mTotal, static_cast<int64_t>(mBase_));
        for (int64_t mIter = 0; mIter < numMChunks; ++mIter, ++globalMCount) {
            const int32_t slot = static_cast<int32_t>(globalMCount & 1);
            if (globalMCount >= 2) {
                CrossCoreWaitFlag(FLAG_Y_DONE[slot]);
            }
            const int64_t mStart = mIter * static_cast<int64_t>(mBase_);
            int64_t mAct = mTotal - mStart;
            if (mAct > mBase_) {
                mAct = mBase_;
            }
            const int64_t mPad = CeilAlign(mAct, 16);
            load3dParams.mExtension = static_cast<uint16_t>(mPad);
            load3dParams.mStartPt = static_cast<uint16_t>(mStart);
            mmParams.m = static_cast<uint16_t>(mPad);

            LocalTensor<float> l0c = qCO1_.AllocTensor<float>();
            bool firstK = true;

            for (int64_t c1Start = 0; c1Start < c1Total_; c1Start += c1L1_) {
                int64_t c1Cur = c1Total_ - c1Start;
                if (c1Cur > c1L1_) {
                    c1Cur = c1L1_;
                }
                LocalTensor<T> l1a = l1aPreloadAll ? l1aPre : LocalTensor<T>();
                if (!l1aPreloadAll) {
                    LocalTensor<T> aBuf = qA1_.AllocTensor<T>();
                    LoadL1AChunk(aBuf, nIdx, ihStart, ihLoadCnt, c1Start, c1Cur, wsSliceElems);
                    qA1_.EnQue(aBuf);
                    l1a = qA1_.DeQue<T>();
                }
                load3dParams.channelSize = static_cast<uint16_t>(c1Cur * C0);

                const int64_t k1InL1 = c1Cur * kEffSize_;
                for (int64_t k1Chunk = 0; k1Chunk < k1InL1; k1Chunk += k1L1_) {
                    int64_t k1CurL1 = k1InL1 - k1Chunk;
                    if (k1CurL1 > k1L1_) {
                        k1CurL1 = k1L1_;
                    }
                    LocalTensor<T> l1b = l1bPreloadAll ? l1bPre : LocalTensor<T>();
                    if (!l1bPreloadAll) {
                        LocalTensor<T> bBuf = qB1_.AllocTensor<T>();
                        DataCopy(
                            bBuf, wsWGm_[wsWCoBase + (c1Start * kEffSize_ + k1Chunk) * nPad * C0],
                            static_cast<uint32_t>(k1CurL1 * nPad * C0));
                        qB1_.EnQue(bBuf);
                        l1b = qB1_.DeQue<T>();
                    }

                    for (int64_t k1Sub = 0; k1Sub < k1CurL1; k1Sub += k1Base_) {
                        int64_t k1Step = k1CurL1 - k1Sub;
                        if (k1Step > k1Base_) {
                            k1Step = k1Base_;
                        }
                        const int64_t kStep = k1Step * C0;

                        LocalTensor<T> l0a = qA2_.AllocTensor<T>();
                        load3dParams.kExtension = static_cast<uint16_t>(kStep);
                        load3dParams.kStartPt = static_cast<uint16_t>((k1Chunk + k1Sub) * C0);
                        LoadData(l0a, l1a, load3dParams);
                        qA2_.EnQue(l0a);

                        LocalTensor<T> l0b = qB2_.AllocTensor<T>();
                        const int64_t l1bSlice = l1bPreloadAll
                            ? (c1Start * kEffSize_ + k1Chunk + k1Sub)
                            : k1Sub;
                        load2dParams.repeatTimes = static_cast<uint8_t>(k1Step * n1);
                        LoadData(l0b, l1b[l1bSlice * nPad * C0], load2dParams);
                        qB2_.EnQue(l0b);

                        LocalTensor<T> l0aReady = qA2_.DeQue<T>();
                        LocalTensor<T> l0bReady = qB2_.DeQue<T>();
                        mmParams.k = static_cast<uint16_t>(kStep);
                        if (firstK && hasBias_ != 0) {
                            mmParams.cmatrixInitVal = false;
                            mmParams.cmatrixSource = true;
                            Mmad(l0c, l0aReady, l0bReady, c2BiasPre, mmParams);
                        } else {
                            mmParams.cmatrixInitVal = firstK;
                            mmParams.cmatrixSource = false;
                            Mmad(l0c, l0aReady, l0bReady, mmParams);
                        }
                        if ((mPad >> 4) * n1 <= 16) {
                            PipeBarrier<PIPE_M>();
                        }
                        firstK = false;
                        qA2_.FreeTensor(l0aReady);
                        qB2_.FreeTensor(l0bReady);
                    }

                    if (!l1bPreloadAll) {
                        qB1_.FreeTensor(l1b);
                    }
                }

                if (!l1aPreloadAll) {
                    qA1_.FreeTensor(l1a);
                }
            }

            qCO1_.EnQue(l0c);
            LocalTensor<float> l0cReady = qCO1_.DeQue<float>();
            fpParams.mSize = static_cast<uint16_t>(mPad);
            fpParams.srcStride = static_cast<uint16_t>(mPad);
            if constexpr (sizeof(T) == 2) {
                fpParams.quantPre = QuantMode_t::F322F16;
                fpParams.dstStride = static_cast<uint32_t>(mPad);
            } else {
                fpParams.quantPre = QuantMode_t::NoQuant;
                fpParams.dstStride = static_cast<uint32_t>(mPad * 2);
            }
            Fixpipe<T, float, CFG_NZ>(wsYGm_[wsYBase + slot * wsYSlotElems_], l0cReady, fpParams);
            qCO1_.FreeTensor(l0cReady);
            CrossCoreSetFlag<CROSS_MODE_BLOCK, PIPE_FIX>(FLAG_Y_READY[slot]);
        }
    }

    if (yMode_ != 0) {
        qA1_.FreeTensor(l1Base);
    } else if (l1aValid) {
        qA1_.FreeTensor(l1aPre);
    }
    if (l1bValid) {
        qB1_.FreeTensor((yMode_ >= 2) ? l1bBase : l1bPre);
    } else if (yMode_ >= 2) {
        qB1_.FreeTensor(l1bBase);
    }
    if (yMode_ >= 2) {
        for (int32_t i = 0; i < wbCnt_; ++i) {
            if (hasBias_ != 0) {
                qBiasC1_.FreeTensor(c1BiasAll[i]);
            }
        }
    }
    if (c2BiasValid) {
        qBiasC2_.FreeTensor(c2BiasPre);
    }

    const int64_t pendingStart = (globalMCount >= 2) ? (globalMCount - 2) : 0;
    for (int64_t p = pendingStart; p < globalMCount; ++p) {
        CrossCoreWaitFlag(FLAG_Y_DONE[static_cast<int32_t>(p & 1)]);
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::EmitWsY(
    int64_t nIdx, int64_t coStart, int64_t coCnt, int64_t qhStart,
    int64_t mStart, int64_t mAct, const GlobalTensor<T>& wsYSlotGm)
{
    const int64_t mPad = CeilAlign(mAct, 16);
    const int64_t n1Co = CeilDiv(coCnt, 16);
    const uint8_t tdRep = static_cast<uint8_t>(mPad >> 4);
    const int64_t nzSliceElems = mPad * 16;

    // Partition work cleanly between AIV0 (subId_==0) and AIV1 (subId_==1)
    int64_t n1CoBegin = 0;
    int64_t n1CoEnd = n1Co;
    int64_t phBegin = 0;
    int64_t phEnd = stride_;
    int64_t singleN1CoBegin = 0;
    int64_t singleN1CoEnd = coCnt;
    if (n1Co >= 2) {
        const int64_t split = n1Co / 2;
        n1CoBegin = (subId_ == 0) ? 0 : split;
        n1CoEnd = (subId_ == 0) ? split : n1Co;
    } else if (stride_ >= 2) {
        if ((wOut_ % ALIGN_ELEMS) == 0) {
            const int64_t phSplit = stride_ / 2;
            phBegin = (subId_ == 0) ? 0 : phSplit;
            phEnd = (subId_ == 0) ? phSplit : stride_;
        } else {
            if (subId_ != 0) {
                return;
            }
        }
    } else {
        int64_t splitCo = CeilAlign(coCnt / 2, coSplitAlign_);
        if (splitCo > coCnt) {
            splitCo = coCnt;
        }
        singleN1CoBegin = (subId_ == 0) ? 0 : splitCo;
        singleN1CoEnd = (subId_ == 0) ? splitCo : coCnt;
        if (singleN1CoBegin >= singleN1CoEnd) {
            return;
        }
    }

    if (stride_ == 1) {
        if (n1CoBegin < n1CoEnd) {
            LocalTensor<T> ubIn0 = inQueue_.AllocTensor<T>();
            DataCopy(ubIn0, wsYSlotGm[n1CoBegin * nzSliceElems], static_cast<uint32_t>(nzSliceElems));
            inQueue_.EnQue(ubIn0);
        }
        for (int64_t n1CoIdx = n1CoBegin; n1CoIdx < n1CoEnd; ++n1CoIdx) {
            if (n1CoIdx + 1 < n1CoEnd) {
                LocalTensor<T> ubInNxt = inQueue_.AllocTensor<T>();
                DataCopy(ubInNxt, wsYSlotGm[(n1CoIdx + 1) * nzSliceElems], static_cast<uint32_t>(nzSliceElems));
                inQueue_.EnQue(ubInNxt);
            }

            const int64_t chLocalStart = (n1Co >= 2) ? (n1CoIdx * 16) : singleN1CoBegin;
            const int64_t chLocalEnd = (n1Co >= 2)
                ? (((n1CoIdx + 1) * 16 < coCnt) ? ((n1CoIdx + 1) * 16) : coCnt)
                : singleN1CoEnd;
            const int64_t chOffIn16 = chLocalStart - n1CoIdx * 16;
            const int64_t myChCnt = chLocalEnd - chLocalStart;

            LocalTensor<T> ubInReady = inQueue_.DeQue<T>();
            if (myChCnt <= 0) {
                inQueue_.FreeTensor(ubInReady);
                continue;
            }

            LocalTensor<T> ubOut = outQueue_.AllocTensor<T>();
            if constexpr (sizeof(T) == 2) {
                uint64_t srcList[16];
                uint64_t dstList[16];
                for (int32_t i = 0; i < 16; ++i) {
                    srcList[i] = reinterpret_cast<uint64_t>(ubInReady[i * 16].GetPhyAddr());
                    dstList[i] = reinterpret_cast<uint64_t>(ubOut[i * mPad].GetPhyAddr());
                }
                TransDataTo5HDParams tdParams{};
                tdParams.dstHighHalf = false;
                tdParams.srcHighHalf = false;
                tdParams.repeatTimes = tdRep;
                tdParams.srcRepStride = (tdRep == 1) ? 0 : 16;
                tdParams.dstRepStride = (tdRep == 1) ? 0 : 1;
                TransDataTo5HD<half>(dstList, srcList, tdParams);
            } else {
                LocalTensor<uint32_t> transOff = fp32TransOffBuf_.Get<uint32_t>();
                if (mPad == mBase_) {
                    Gather(ubOut, ubInReady, transOff, 0U, static_cast<uint32_t>(16 * mPad));
                } else {
                    for (int64_t c0 = 0; c0 < 16; ++c0) {
                        Gather(ubOut[c0 * mPad], ubInReady, transOff[c0 * mBase_], 0U, static_cast<uint32_t>(mPad));
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            inQueue_.FreeTensor(ubInReady);
            outQueue_.EnQue(ubOut);

            LocalTensor<T> ubOutReady = outQueue_.DeQue<T>();
            const int64_t yOffset =
                nIdx * yBatchStride_ + (coStart + chLocalStart) * yChannelStride_ + qhStart * wOut_ + mStart;
            DataCopyExtParams copyOutParams{
                static_cast<uint16_t>(myChCnt),
                static_cast<uint32_t>(mAct * static_cast<int64_t>(sizeof(T))),
                0,
                static_cast<uint32_t>((yChannelStride_ - mAct) * static_cast<int64_t>(sizeof(T))),
                0};
            DataCopyPad(yGm_[yOffset], ubOutReady[chOffIn16 * mPad], copyOutParams);
            outQueue_.FreeTensor(ubOutReady);
        }
        return;
    }

    // Merged polyphase stride >= 2 emit
    LocalTensor<T> yPhase = yPhaseBuf_.Get<T>();
    LocalTensor<uint32_t> fullOff = offBuf_.Get<uint32_t>();
    const int64_t pwStep = 16 * static_cast<int64_t>(mBase_);

    if (fusePh2_) {
        const int64_t rowPair = 2 * wOut_;
        for (int64_t n1CoIdx = n1CoBegin; n1CoIdx < n1CoEnd; ++n1CoIdx) {
            const int64_t coLocalBase = n1CoIdx * 16;
            int64_t n0Valid = coCnt - coLocalBase;
            if (n0Valid > 16) {
                n0Valid = 16;
            }
            if (n0Valid <= 0) {
                continue;
            }

            // Flat 4-phase (ph=0..1, pw=0..1) load with 1-ahead prefetch (zero MTE2 bubble between ph=0 and ph=1)
            const int64_t n1Base = n1CoIdx * 4;
            {
                LocalTensor<T> ubIn0 = inQueue_.AllocTensor<T>();
                DataCopy(ubIn0, wsYSlotGm[n1Base * nzSliceElems], static_cast<uint32_t>(nzSliceElems));
                inQueue_.EnQue(ubIn0);
            }
            for (int64_t pIdx = 0; pIdx < 4; ++pIdx) {
                if (pIdx + 1 < 4) {
                    LocalTensor<T> ubInNxt = inQueue_.AllocTensor<T>();
                    DataCopy(ubInNxt, wsYSlotGm[(n1Base + pIdx + 1) * nzSliceElems], static_cast<uint32_t>(nzSliceElems));
                    inQueue_.EnQue(ubInNxt);
                }
                LocalTensor<T> ubInReady = inQueue_.DeQue<T>();
                const int64_t dstBase = pIdx * pwStep;
                if constexpr (sizeof(T) == 2) {
                    uint64_t srcList[16];
                    uint64_t dstList[16];
                    for (int32_t i = 0; i < 16; ++i) {
                        srcList[i] = reinterpret_cast<uint64_t>(ubInReady[i * 16].GetPhyAddr());
                        dstList[i] = reinterpret_cast<uint64_t>(yPhase[dstBase + i * mBase_].GetPhyAddr());
                    }
                    TransDataTo5HDParams tdParams{};
                    tdParams.dstHighHalf = false;
                    tdParams.srcHighHalf = false;
                    tdParams.repeatTimes = tdRep;
                    tdParams.srcRepStride = (tdRep == 1) ? 0 : 16;
                    tdParams.dstRepStride = (tdRep == 1) ? 0 : 1;
                    TransDataTo5HD<half>(dstList, srcList, tdParams);
                } else {
                    LocalTensor<uint32_t> transOff = fp32TransOffBuf_.Get<uint32_t>();
                    if (mPad == mBase_) {
                        Gather(yPhase[dstBase], ubInReady, transOff, 0U, static_cast<uint32_t>(16 * mBase_));
                    } else {
                        for (int64_t c0 = 0; c0 < 16; ++c0) {
                            Gather(
                                yPhase[dstBase + c0 * mBase_], ubInReady, transOff[c0 * mBase_],
                                0U, static_cast<uint32_t>(mPad));
                        }
                    }
                }
                PipeBarrier<PIPE_V>();
                inQueue_.FreeTensor(ubInReady);
            }

            // Emit qH rows: fuse 2*fuseQhBatch_ contiguous oh rows per Gather + DataCopyPad on interior rows
            const int64_t fuseUnit = 2 * fuseQhBatch_ * wOut_;
            int64_t p = 0;
            while (p < mAct) {
                const int64_t qhLocal = (mStart + p) / qW_;
                const int64_t oh0 = (qhMin_ + qhStart + qhLocal) * 2 - padding_;
                const int64_t ohLast = oh0 + 2 * fuseQhBatch_ - 1;
                if (p + fuseQhBatch_ * qW_ <= mAct && oh0 >= 0 && ohLast < hOut_) {
                    for (int64_t cStart = 0; cStart < n0Valid; cStart += offChBatch_) {
                        int64_t cCur = n0Valid - cStart;
                        if (cCur > offChBatch_) {
                            cCur = offChBatch_;
                        }
                        LocalTensor<T> ubOut = outQueue_.AllocTensor<T>();
                        Gather(
                            ubOut, yPhase, fullOff,
                            static_cast<uint32_t>((cStart * mBase_ + p) * static_cast<int64_t>(sizeof(T))),
                            static_cast<uint32_t>(cCur * fuseUnit));
                        PipeBarrier<PIPE_V>();
                        outQueue_.EnQue(ubOut);

                        LocalTensor<T> ubOutReady = outQueue_.DeQue<T>();
                        const int64_t yOff =
                            nIdx * yBatchStride_ + (coStart + coLocalBase + cStart) * yChannelStride_ + oh0 * wOut_;
                        DataCopyExtParams copyOutParams{
                            static_cast<uint16_t>(cCur),
                            static_cast<uint32_t>(fuseUnit * static_cast<int64_t>(sizeof(T))),
                            0,
                            static_cast<uint32_t>((yChannelStride_ - fuseUnit) * static_cast<int64_t>(sizeof(T))),
                            0};
                        DataCopyPad(yGm_[yOff], ubOutReady, copyOutParams);
                        outQueue_.FreeTensor(ubOutReady);
                    }
                    p += fuseQhBatch_ * qW_;
                } else {
                    const int64_t oh1 = oh0 + 1;
                    if (oh0 >= 0 && oh1 < hOut_) {
                        for (int64_t cStart = 0; cStart < n0Valid; ++cStart) {
                            LocalTensor<T> ubOut = outQueue_.AllocTensor<T>();
                            Gather(
                                ubOut, yPhase, fullOff,
                                static_cast<uint32_t>((cStart * mBase_ + p) * static_cast<int64_t>(sizeof(T))),
                                static_cast<uint32_t>(rowPair));
                            PipeBarrier<PIPE_V>();
                            outQueue_.EnQue(ubOut);

                            LocalTensor<T> ubOutReady = outQueue_.DeQue<T>();
                            const int64_t yOff =
                                nIdx * yBatchStride_ + (coStart + coLocalBase + cStart) * yChannelStride_ + oh0 * wOut_;
                            DataCopyExtParams copyOutParams{
                                1,
                                static_cast<uint32_t>(rowPair * static_cast<int64_t>(sizeof(T))),
                                0, 0, 0};
                            DataCopyPad(yGm_[yOff], ubOutReady, copyOutParams);
                            outQueue_.FreeTensor(ubOutReady);
                        }
                    } else {
                        for (int64_t ph = 0; ph < 2; ++ph) {
                            const int64_t oh = oh0 + ph;
                            if (oh < 0 || oh >= hOut_) {
                                continue;
                            }
                            LocalTensor<uint32_t> singleOff = fullOff[ph * wOut_];
                            for (int64_t cStart = 0; cStart < n0Valid; ++cStart) {
                                LocalTensor<T> ubOut = outQueue_.AllocTensor<T>();
                                Gather(
                                    ubOut, yPhase, singleOff,
                                    static_cast<uint32_t>((cStart * mBase_ + p) * static_cast<int64_t>(sizeof(T))),
                                    static_cast<uint32_t>(wOut_));
                                PipeBarrier<PIPE_V>();
                                outQueue_.EnQue(ubOut);

                                LocalTensor<T> ubOutReady = outQueue_.DeQue<T>();
                                const int64_t yOff =
                                    nIdx * yBatchStride_ + (coStart + coLocalBase + cStart) * yChannelStride_ + oh * wOut_;
                                DataCopyExtParams copyOutParams{
                                    1,
                                    static_cast<uint32_t>(wOut_ * static_cast<int64_t>(sizeof(T))),
                                    0, 0, 0};
                                DataCopyPad(yGm_[yOff], ubOutReady, copyOutParams);
                                outQueue_.FreeTensor(ubOutReady);
                            }
                        }
                    }
                    p += qW_;
                }
            }
        }
        return;
    }

    for (int64_t n1CoIdx = n1CoBegin; n1CoIdx < n1CoEnd; ++n1CoIdx) {
        const int64_t coLocalBase = n1CoIdx * 16;
        int64_t n0Valid = coCnt - coLocalBase;
        if (n0Valid > 16) {
            n0Valid = 16;
        }
        if (n0Valid <= 0) {
            continue;
        }

        for (int64_t ph = phBegin; ph < phEnd; ++ph) {
            // Prefetch pw=0 and overlap MTE2 with V across pw=0..S-1
            {
                const int64_t n1Idx0 = (n1CoIdx * stride_ + ph) * stride_;
                LocalTensor<T> ubIn0 = inQueue_.AllocTensor<T>();
                DataCopy(ubIn0, wsYSlotGm[n1Idx0 * nzSliceElems], static_cast<uint32_t>(nzSliceElems));
                inQueue_.EnQue(ubIn0);
            }
            for (int64_t pw = 0; pw < stride_; ++pw) {
                if (pw + 1 < stride_) {
                    const int64_t n1IdxNxt = (n1CoIdx * stride_ + ph) * stride_ + (pw + 1);
                    LocalTensor<T> ubInNxt = inQueue_.AllocTensor<T>();
                    DataCopy(ubInNxt, wsYSlotGm[n1IdxNxt * nzSliceElems], static_cast<uint32_t>(nzSliceElems));
                    inQueue_.EnQue(ubInNxt);
                }

                LocalTensor<T> ubInReady = inQueue_.DeQue<T>();
                const int64_t dstBase = pw * pwStep;
                if constexpr (sizeof(T) == 2) {
                    uint64_t srcList[16];
                    uint64_t dstList[16];
                    for (int32_t i = 0; i < 16; ++i) {
                        srcList[i] = reinterpret_cast<uint64_t>(ubInReady[i * 16].GetPhyAddr());
                        dstList[i] = reinterpret_cast<uint64_t>(yPhase[dstBase + i * mBase_].GetPhyAddr());
                    }
                    TransDataTo5HDParams tdParams{};
                    tdParams.dstHighHalf = false;
                    tdParams.srcHighHalf = false;
                    tdParams.repeatTimes = tdRep;
                    tdParams.srcRepStride = (tdRep == 1) ? 0 : 16;
                    tdParams.dstRepStride = (tdRep == 1) ? 0 : 1;
                    TransDataTo5HD<half>(dstList, srcList, tdParams);
                } else {
                    LocalTensor<uint32_t> transOff = fp32TransOffBuf_.Get<uint32_t>();
                    if (mPad == mBase_) {
                        Gather(yPhase[dstBase], ubInReady, transOff, 0U, static_cast<uint32_t>(16 * mBase_));
                    } else {
                        for (int64_t c0 = 0; c0 < 16; ++c0) {
                            Gather(
                                yPhase[dstBase + c0 * mBase_], ubInReady, transOff[c0 * mBase_],
                                0U, static_cast<uint32_t>(mPad));
                        }
                    }
                }
                PipeBarrier<PIPE_V>();
                inQueue_.FreeTensor(ubInReady);
            }

            // Emit each row segment covered by [mStart, mStart + mAct)
            int64_t p = 0;
            while (p < mAct) {
                const int64_t lin = mStart + p;
                const int64_t qhLocal = lin / qW_;
                const int64_t qwBegin = lin % qW_;
                int64_t qwCnt = qW_ - qwBegin;
                if (qwCnt > mAct - p) {
                    qwCnt = mAct - p;
                }
                const int64_t oh = (qhMin_ + qhStart + qhLocal) * stride_ + ph - padding_;
                if (oh >= 0 && oh < hOut_) {
                    int64_t owBegin = (qwMin_ + qwBegin) * stride_ - padding_;
                    if (owBegin < 0) {
                        owBegin = 0;
                    }
                    int64_t owEnd = (qwMin_ + qwBegin + qwCnt) * stride_ - padding_;
                    if (owEnd > wOut_) {
                        owEnd = wOut_;
                    }
                    const int64_t owCnt = owEnd - owBegin;
                    if (owCnt > 0) {
                        const int64_t owPad = CeilAlign(owCnt, ALIGN_ELEMS);
                        if (qwBegin == 0) {
                            int64_t batchStep = MAX_OUT_ELEMS / wOutPad_;
                            if (batchStep > offChBatch_) {
                                batchStep = offChBatch_;
                            }
                            if (batchStep < 1) {
                                batchStep = 1;
                            }
                            for (int64_t cStart = 0; cStart < n0Valid; cStart += batchStep) {
                                int64_t cCur = n0Valid - cStart;
                                if (cCur > batchStep) {
                                    cCur = batchStep;
                                }
                                LocalTensor<T> ubOut = outQueue_.AllocTensor<T>();
                                Gather(
                                    ubOut, yPhase, fullOff,
                                    static_cast<uint32_t>((cStart * mBase_ + p) * static_cast<int64_t>(sizeof(T))),
                                    static_cast<uint32_t>(cCur * wOutPad_));
                                PipeBarrier<PIPE_V>();
                                outQueue_.EnQue(ubOut);

                                LocalTensor<T> ubOutReady = outQueue_.DeQue<T>();
                                const int64_t yOff =
                                    nIdx * yBatchStride_ + (coStart + coLocalBase + cStart) * yChannelStride_ + oh * wOut_;
                                DataCopyExtParams copyOutParams{
                                    static_cast<uint16_t>(cCur),
                                    static_cast<uint32_t>(owCnt * static_cast<int64_t>(sizeof(T))),
                                    static_cast<uint32_t>((wOutPad_ - owPad) >> ALIGN_SHIFT),
                                    static_cast<uint32_t>((yChannelStride_ - owCnt) * static_cast<int64_t>(sizeof(T))),
                                    0};
                                DataCopyPad(yGm_[yOff], ubOutReady, copyOutParams);
                                outQueue_.FreeTensor(ubOutReady);
                            }
                        } else {
                            if (cachedPartQwBegin_ != qwBegin || cachedPartQwCnt_ != qwCnt) {
                                LocalTensor<int32_t> pOffInt = partOffBuf_.Get<int32_t>();
                                int64_t curQw0 = FloorDiv(owBegin + padding_, stride_) - qwMin_;
                                int64_t curPw = (owBegin + padding_) - (curQw0 + qwMin_) * stride_;
                                for (int64_t k = 0; k < owCnt; ++k) {
                                    const int64_t relP = curQw0 - qwBegin;
                                    pOffInt.SetValue(
                                        static_cast<int32_t>(k),
                                        static_cast<int32_t>((curPw * pwStep + relP) * static_cast<int64_t>(sizeof(T))));
                                    if (++curPw == stride_) {
                                        curPw = 0;
                                        ++curQw0;
                                    }
                                }
                                for (int64_t k = owCnt; k < owPad; ++k) {
                                    pOffInt.SetValue(static_cast<int32_t>(k), 0);
                                }
                                PipeBarrier<PIPE_ALL>();
                                if (offChBatch_ > 1) {
                                    const int32_t chDelta = static_cast<int32_t>(static_cast<int64_t>(mBase_) * sizeof(T));
                                    for (int64_t c0 = 1; c0 < offChBatch_; ++c0) {
                                        Adds(
                                            pOffInt[c0 * owPad], pOffInt[0],
                                            static_cast<int32_t>(c0) * chDelta, static_cast<int32_t>(owPad));
                                    }
                                    PipeBarrier<PIPE_V>();
                                }
                                cachedPartQwBegin_ = qwBegin;
                                cachedPartQwCnt_ = qwCnt;
                            }
                            LocalTensor<uint32_t> partOff = partOffBuf_.Get<uint32_t>();
                            int64_t batchStep = MAX_OUT_ELEMS / owPad;
                            if (batchStep > offChBatch_) {
                                batchStep = offChBatch_;
                            }
                            if (batchStep < 1) {
                                batchStep = 1;
                            }
                            for (int64_t cStart = 0; cStart < n0Valid; cStart += batchStep) {
                                int64_t cCur = n0Valid - cStart;
                                if (cCur > batchStep) {
                                    cCur = batchStep;
                                }
                                LocalTensor<T> ubOut = outQueue_.AllocTensor<T>();
                                Gather(
                                    ubOut, yPhase, partOff,
                                    static_cast<uint32_t>((cStart * mBase_ + p) * static_cast<int64_t>(sizeof(T))),
                                    static_cast<uint32_t>(cCur * owPad));
                                PipeBarrier<PIPE_V>();
                                outQueue_.EnQue(ubOut);

                                LocalTensor<T> ubOutReady = outQueue_.DeQue<T>();
                                const int64_t yOff =
                                    nIdx * yBatchStride_ + (coStart + coLocalBase + cStart) * yChannelStride_ +
                                    oh * wOut_ + owBegin;
                                DataCopyExtParams copyOutParams{
                                    static_cast<uint16_t>(cCur),
                                    static_cast<uint32_t>(owCnt * static_cast<int64_t>(sizeof(T))),
                                    0,
                                    static_cast<uint32_t>((yChannelStride_ - owCnt) * static_cast<int64_t>(sizeof(T))),
                                    0};
                                DataCopyPad(yGm_[yOff], ubOutReady, copyOutParams);
                                outQueue_.FreeTensor(ubOutReady);
                            }
                        }
                    }
                }
                p += qwCnt;
            }
        }
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::WaitWsReady()
{
    while (GetSystemCycle() - tEntry_ < WS_READY_CYCLES) {
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::ProcessAiv()
{
    constexpr uint16_t FLAG_Y_READY[2] = {FLAG_Y_READY_0, FLAG_Y_READY_1};
    constexpr uint16_t FLAG_Y_DONE[2] = {FLAG_Y_DONE_0, FLAG_Y_DONE_1};

    if (yMode_ == 0) {
        WaitWsReady();
    }
    // Collaboratively pack global wsX, wsW, and wsBias ONCE across all 2*usedCoreNum AIVs,
    // then sync all AIVs via pure hardware FFTS+ (mode 0x0) before signaling paired AIC (mode 0x2).
    PackWsXGlobal();
    if (yMode_ == 1) {
        // the image went to y; the weights and the bias are the first stores into the declared workspace: they
        // wait for the AICs, not for a timer
        CrossCoreWaitFlag(FLAG_AIC_UP);
        CrossCoreSetFlag<0x0, PIPE_MTE3>(FLAG_AIV_SYNC);
        CrossCoreWaitFlag(FLAG_AIV_SYNC);
    }
    if (yMode_ != 3) {
        PackWsWGlobal();
        PackWsBiasGlobal();
    }
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0x0, PIPE_MTE3>(FLAG_AIV_SYNC);
    CrossCoreWaitFlag(FLAG_AIV_SYNC);
    CrossCoreSetFlag<CROSS_MODE_BLOCK, PIPE_MTE3>(FLAG_IN_READY);

    if (yMode_ != 0) {
        // The AIC holds this AIC's bands in L1; wait for every AIC before the first emit touches the image.
        CrossCoreWaitFlag(FLAG_L1_DONE);
        CrossCoreSetFlag<0x0, PIPE_MTE3>(FLAG_L1_SYNC);
        CrossCoreWaitFlag(FLAG_L1_SYNC);
        CrossCoreSetFlag<CROSS_MODE_BLOCK, PIPE_MTE3>(FLAG_L1_GO);
    }
    if (yMode_ == 3) {
        // every AIC holds the image in L1: the packed weights and the bias may now go over it
        if (wSplit_ < coBlocks_ && WS_READY_AIC_CYCLES > 0) {
            // diagnostic: the co blocks beyond wSplit_ and the bias go into the declared workspace.  Its front is
            // clear anyway: FLAG_L1_GO is behind the L1 fill of every cube core
            WaitWsReady();
        }
        if (SPIN_E2 > 0) {
            const int64_t t0 = GetSystemCycle();
            while (GetSystemCycle() - t0 < SPIN_E2) {
            }
        }
        PackWsWGlobal();
        PackWsBiasGlobal();
        PipeBarrier<PIPE_ALL>();
        CrossCoreSetFlag<0x0, PIPE_MTE3>(FLAG_W_SYNC);
        CrossCoreWaitFlag(FLAG_W_SYNC);
        if (SPIN_E1 > 0) {
            const int64_t t0 = GetSystemCycle();
            while (GetSystemCycle() - t0 < SPIN_E1) {
            }
        }
        CrossCoreSetFlag<CROSS_MODE_BLOCK, PIPE_MTE3>(FLAG_W_READY);
        // no emit before every AIC holds its weights: the first tiles overwrite y[0, W)
        CrossCoreWaitFlag(FLAG_WL_DONE);
        CrossCoreSetFlag<0x0, PIPE_MTE3>(FLAG_WL_SYNC);
        CrossCoreWaitFlag(FLAG_WL_SYNC);
        CrossCoreSetFlag<CROSS_MODE_BLOCK, PIPE_MTE3>(FLAG_WL_GO);
    }

    // Overlaps with AIC's first Mmad while AIC computes the initial output chunk
    if constexpr (sizeof(T) == 4) {
        BuildFp32EmitTransOff();
    }

    const int64_t wsYBase = aicId_ * 2 * wsYSlotElems_;
    int64_t globalMCount = 0;

    for (int64_t tileIdx = tileBegin_; tileIdx < tileEnd_; ++tileIdx) {
        int64_t nIdx = 0;
        int64_t coBlk = 0;
        int64_t coStart = 0;
        int64_t coCnt = 0;
        int64_t qhStart = 0;
        int64_t qhCnt = 0;
        int64_t ihStart = 0;
        int64_t ihEnd = 0;
        DecodeTile(tileIdx, nIdx, coBlk, coStart, coCnt, qhStart, qhCnt, ihStart, ihEnd);

        const int64_t mTotal = qhCnt * qW_;
        const int64_t numMChunks = CeilDiv(mTotal, static_cast<int64_t>(mBase_));
        for (int64_t mIter = 0; mIter < numMChunks; ++mIter, ++globalMCount) {
            const int32_t slot = static_cast<int32_t>(globalMCount & 1);
            CrossCoreWaitFlag(FLAG_Y_READY[slot]);
            const int64_t mStart = mIter * static_cast<int64_t>(mBase_);
            int64_t mAct = mTotal - mStart;
            if (mAct > mBase_) {
                mAct = mBase_;
            }
            EmitWsY(nIdx, coStart, coCnt, qhStart, mStart, mAct, wsYGm_[wsYBase + slot * wsYSlotElems_]);
            CrossCoreSetFlag<CROSS_MODE_BLOCK, PIPE_MTE2>(FLAG_Y_DONE[slot]);
        }
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T>
__aicore__ inline void ConvTranspose2DDirectConv<T>::Process()
{
    tEntry_ = GetSystemCycle();
    if (aicId_ >= usedCoreNum_) {
        return;
    }
    if ASCEND_IS_AIC {
        ProcessAic();
    }
    if ASCEND_IS_AIV {
        ProcessAiv();
    }
}

// The tiling fields ConvTranspose2DTiny reads.
struct TinyArgs {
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
    int64_t dilation = 1;
    int32_t hasBias = 0;
    int32_t usedCoreNum = 1;
    int32_t tasksPerPair = 1;
    int32_t rowsPerTask = 1;
    int32_t banks = 1;
    int32_t loadRowElems = 0;
    int32_t phaseRowElems = 0;
    GM_ADDR rowAddr = nullptr;
};

// The host packs those fields into four 64-bit words. All cores read the tiling buffer at the same
// moment and the loads queue behind each other, so the number of loads, not their width, is what a
// many-core shape pays for.
__aicore__ inline void LoadTinyArgs(GM_ADDR tiling, TinyArgs& a)
{
    constexpr int64_t word = static_cast<int64_t>(sizeof(int64_t));
    const int64_t base = static_cast<int64_t>(offsetof(ConvTranspose2DTilingData, tinyPack)) / word;
    GlobalTensor<int64_t> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tiling), static_cast<uint64_t>(base + 4));
    const int64_t w0 = g.GetValue(base);
    const int64_t w1 = g.GetValue(base + 1);
    const int64_t w2 = g.GetValue(base + 2);
    const int64_t w3 = g.GetValue(base + 3);
    a.n = w0 & 0xFFFF;
    a.cIn = (w0 >> 16) & 0xFFFF;
    a.hIn = (w0 >> 32) & 0xFFFF;
    a.wIn = w0 >> 48;
    a.cOut = w1 & 0xFFFF;
    a.kH = (w1 >> 16) & 0xFF;
    a.kW = (w1 >> 24) & 0xFF;
    a.hOut = (w1 >> 32) & 0xFFFF;
    a.wOut = w1 >> 48;
    a.stride = w2 & 0xFF;
    a.padding = (w2 >> 8) & 0xFF;
    a.dilation = (w2 >> 16) & 0xFF;
    a.hasBias = static_cast<int32_t>((w2 >> 24) & 0xFF);
    a.usedCoreNum = static_cast<int32_t>((w2 >> 32) & 0xFF);
    a.tasksPerPair = static_cast<int32_t>((w2 >> 40) & 0xFF);
    a.rowsPerTask = static_cast<int32_t>(w3 & 0xFFFF);
    a.banks = static_cast<int32_t>((w3 >> 16) & 0xFF);
    a.loadRowElems = static_cast<int32_t>((w3 >> 24) & 0xFF);
    a.phaseRowElems = static_cast<int32_t>((w3 >> 32) & 0x1FF);
}

constexpr int32_t TINY_MAX_SHIFTS = 16;

// The Tiny host admits a shape when its buffers fit into the platform's UB minus a reserve; the kernel
// takes that room plus the table rows as one buffer and carves the rest out of it.
constexpr uint32_t TINY_UB_POOL = 172032 + 2048;

// One area of the Tiny kernel's single UB buffer: the Get<T>() of a TBuf, none of the bookkeeping.
struct TinyBuf {
    LocalTensor<uint8_t> view;

    template <typename U>
    __aicore__ inline LocalTensor<U> Get() const
    {
        return view.ReinterpretCast<U>();
    }
};

// Start of a fp32 tensor in UB as a plain pointer.
__aicore__ inline __ubuf__ float* TinyAddr(const LocalTensor<float>& t)
{
    return reinterpret_cast<__ubuf__ float*>(static_cast<uint64_t>(t.GetPhyAddr()));
}

// One tap over a contiguous fp32 range. kRepeat: the range is a whole number of 64-lane repeats
// and the vector unit is in normal mask mode with the full mask, so the tap is one instruction.
// Otherwise the caller keeps the unit in counter mode (SetMaskCount before its loop, SetMaskNorm
// after it) and the tap writes the element count first. The Level-2 Axpy would switch the mode
// five times per tap.
template <bool kRepeat>
__aicore__ inline void TinyTap(__ubuf__ float* dst, __ubuf__ float* src, float wVal, int32_t count)
{
    if ASCEND_IS_AIV {
        if constexpr (kRepeat) {
            AxpyIntrinsicsImpl<float, float>(dst, src, wVal, static_cast<uint8_t>(count >> 6),
                UnaryRepeatParams(DEFAULT_BLK_STRIDE, DEFAULT_BLK_STRIDE, DEFAULT_REPEAT_STRIDE,
                    DEFAULT_REPEAT_STRIDE));
        } else {
            SetVectorMask<float, MaskMode::COUNTER>(count);
            AxpyIntrinsicsImpl<float, float>(dst, src, wVal, static_cast<uint8_t>(1),
                UnaryRepeatParams(DEFAULT_BLK_STRIDE, DEFAULT_BLK_STRIDE, DEFAULT_REPEAT_STRIDE,
                    DEFAULT_REPEAT_STRIDE));
        }
    }
}

/*!
 * \brief Tiny-shape kernel (TilingKey 6/7, AIV only).
 *
 * Small shapes are bounded by fixed costs, not by data volume: kernel launch, the tiling argument
 * read, one GM-to-UB round trip and per-instruction issue. So the whole x is kept in UB and every
 * (kh, kw, ci) becomes one Axpy on UB data: the accumulation loop touches no GM. With
 * a_kh = kh * dilation - padding written as a_kh = stride * g + r, an input pixel (ih, iw) lands in
 * phase bucket (r_kh, r_kw) at the compact index (ih + g_kh, iw + g_kw). x is loaded once per n
 * with a single contiguous transfer and gathered into one buffer per distinct column shift g_kw,
 * which turns a tap into a plain 2D block operation; the phase buckets are gathered back into
 * output rows on the way out. A task is a (n, co) pair plus a range of compact rows; all phase
 * buckets of that range live in the task's accumulator because one output row interleaves them.
 * The host only routes shapes here while the Axpy calls per core stay few (TINY_MAX_CALLS).
 */
template <typename T>
class ConvTranspose2DTiny {
public:
    __aicore__ inline ConvTranspose2DTiny() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, const TinyArgs& args);
    __aicore__ inline void Process();

private:
    __aicore__ inline void SeedLoadTables();
    __aicore__ inline void ExpandLoadTables();
    __aicore__ inline void SeedOffsetTable();
    // One area of the single UB buffer, aligned the way TPipe::InitBuffer aligns a buffer.
    __aicore__ inline void Carve(TinyBuf& buf, int64_t bytes)
    {
        const uint32_t size = static_cast<uint32_t>(CeilAlign(bytes, 32));
        buf.view = ubBuf_.Get<uint8_t>()[ubUsed_];
        buf.view.SetSize(size);
        ubUsed_ += size;
    }
    __aicore__ inline void ExpandOffsetTable();
    __aicore__ inline void ExpandTables();
    __aicore__ inline void IssueRows();
    __aicore__ inline void IssueInputs();
    __aicore__ inline void IssueX(int64_t nIdx);
    __aicore__ inline void PrepareX();
    __aicore__ inline void ComputeTask(int64_t coIdx, int64_t qLo, int64_t qHi);
    template <bool kRepeat>
    __aicore__ inline void TapLoop(int64_t coIdx, int64_t qLo, int64_t qHi);
    __aicore__ inline void EmitTask(int64_t nIdx, int64_t coIdx, int64_t qLo, int64_t qHi);
    __aicore__ inline float Weight(int64_t idx);

    TPipe pipe_;
    // x[nIdx] as loaded. For fp32 it is also the gather source and carries the zero region behind
    // the input; for fp16 that role belongs to xRawFBuf_.
    TinyBuf xRawBuf_;
    TinyBuf xRawFBuf_;
    TinyBuf xShiftBuf_;
    TinyBuf loadOffBuf_;
    TinyBuf wBuf_;
    // fp32 copy of w (fp16 input only), so that the per-tap weight read is a plain float load.
    TinyBuf wFBuf_;
    TinyBuf bBuf_;
    TinyBuf accBuf_;
    TinyBuf outFBuf_;
    TinyBuf outTBuf_;
    TinyBuf offBuf_;
    // Row 0 of every column-shift table, then row 0 of every output phase, copied in with the inputs.
    TinyBuf rowBuf_;
    // Every buffer above is an area of this one, handed out in turn by Carve().
    TBuf<QuePosition::VECCALC> ubBuf_;
    uint32_t ubUsed_ = 0;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> wGm_;
    GlobalTensor<float> bGm_;
    GlobalTensor<T> yGm_;

    int64_t n_ = 0;
    int64_t cIn_ = 0;
    int64_t hIn_ = 0;
    int64_t wIn_ = 0;
    int64_t cOut_ = 0;
    int64_t kH_ = 0;
    int64_t kW_ = 0;
    int64_t hOut_ = 0;
    int64_t wOut_ = 0;
    int64_t stride_ = 1;
    int64_t padding_ = 0;
    int64_t dilation_ = 1;
    int32_t hasBias_ = 0;
    int32_t banks_ = 1;
    int32_t shiftCount_ = 0;
    int64_t shiftG_[TINY_MAX_SHIFTS] = {};
    bool shiftValid_[TINY_MAX_SHIFTS] = {};
    int32_t kwShift_[TINY_MAX_SHIFTS] = {};

    // qw_/qh_: output extent in compact (divided by stride) coordinates; lr_: padded fp32 row
    // length shared by x and the accumulator; outRow_: padded length of one output row;
    // rowsPerTask_: compact rows handled by one task.
    int64_t qw_ = 0;
    int64_t qh_ = 0;
    int64_t lr_ = 0;
    int64_t outRow_ = 0;
    int64_t stageElems_ = 0;
    int64_t xTotal_ = 0;
    int64_t xElems_ = 0;
    int64_t wElems_ = 0;
    int64_t bankElems_ = 0;
    int64_t totalTasks_ = 0;
    int64_t tasksPerPair_ = 1;
    int64_t rowsPerTask_ = 1;
    int64_t usedCoreNum_ = 1;
    int64_t xBatchStride_ = 0;
    int64_t yChannelStride_ = 0;
    int64_t yBatchStride_ = 0;
    int64_t pendingN_ = -1;
    int32_t loadRowElems_ = 0;
    int32_t phaseRowElems_ = 0;
    int32_t rowInts_ = 0;
    GM_ADDR rowAddr_ = nullptr;

    int32_t evM2V_ = 0;
    int32_t evVM2_ = 0;
    int32_t evVM3_ = 0;
    int32_t evM3V_ = 0;
    int32_t evM2S_ = 0;
};

template <typename T>
__aicore__ inline void ConvTranspose2DTiny<T>::Init(
    GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, const TinyArgs& args)
{
    n_ = args.n;
    cIn_ = args.cIn;
    hIn_ = args.hIn;
    wIn_ = args.wIn;
    cOut_ = args.cOut;
    kH_ = args.kH;
    kW_ = args.kW;
    hOut_ = args.hOut;
    wOut_ = args.wOut;
    stride_ = args.stride;
    padding_ = args.padding;
    dilation_ = args.dilation;
    hasBias_ = args.hasBias;
    usedCoreNum_ = (args.usedCoreNum > 0) ? args.usedCoreNum : 1;
    tasksPerPair_ = (args.tasksPerPair > 0) ? args.tasksPerPair : 1;
    rowsPerTask_ = (args.rowsPerTask > 0) ? args.rowsPerTask : 1;
    banks_ = (args.banks > 0) ? args.banks : 1;
    loadRowElems_ = args.loadRowElems;
    phaseRowElems_ = args.phaseRowElems;
    rowAddr_ = args.rowAddr;
    pipe_.InitBuffer(ubBuf_, TINY_UB_POOL);
    if (loadRowElems_ > 0) {
        // Whole 32-byte blocks of the tiling data: the load rows, then the phase rows. The copy is the
        // first thing a core issues, so its latency hides behind the buffer set-up below.
        rowInts_ = static_cast<int32_t>(CeilAlign(static_cast<int64_t>(loadRowElems_) + phaseRowElems_, 8));
        Carve(rowBuf_, rowInts_ * static_cast<int32_t>(sizeof(int32_t)));
        IssueRows();
    }
    totalTasks_ = n_ * cOut_ * tasksPerPair_;

    xBatchStride_ = cIn_ * hIn_ * wIn_;
    yChannelStride_ = hOut_ * wOut_;
    yBatchStride_ = cOut_ * yChannelStride_;
    qw_ = CeilDiv(wOut_, stride_);
    qh_ = CeilDiv(hOut_, stride_);
    // fp32 rows; for fp16 output the gathered rows feed the Cast, so they also keep fp16 alignment.
    lr_ = CeilAlign(qw_, (sizeof(T) == 2) ? 16 : 8);
    outRow_ = CeilAlign(wOut_, (sizeof(T) == 2) ? 16 : 8);
    stageElems_ = cIn_ * hIn_ * lr_;
    xTotal_ = cIn_ * hIn_ * wIn_;
    xElems_ = CeilAlign(xTotal_, 32 / static_cast<int64_t>(sizeof(T)));
    wElems_ = cIn_ * cOut_ * kH_ * kW_;
    bankElems_ = stride_ * stride_ * rowsPerTask_ * lr_;

    shiftCount_ = 0;
    for (int64_t kw = 0; kw < kW_; ++kw) {
        const int64_t g = FloorDiv(kw * dilation_ - padding_, stride_);
        if (shiftCount_ == 0 || g != shiftG_[shiftCount_ - 1]) {
            int64_t cnt = wIn_ + g;
            if (cnt > qw_) {
                cnt = qw_;
            }
            if (g > 0) {
                cnt -= g;
            }
            shiftG_[shiftCount_] = g;
            shiftValid_[shiftCount_] = cnt > 0;
            ++shiftCount_;
        }
        kwShift_[kw] = shiftCount_ - 1;
    }

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), static_cast<uint64_t>(n_ * xBatchStride_));
    wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(w), static_cast<uint64_t>(wElems_));
    if (hasBias_ != 0) {
        bGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(b), static_cast<uint64_t>(cOut_));
    }
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), static_cast<uint64_t>(n_ * yBatchStride_));

    // Behind the input sits the zero region for out-of-range gather columns. It spans xTotal_
    // elements because the row offsets of the load table are added to the sentinel too.
    const int64_t srcFloats = xElems_ + xTotal_ + 8;
    if constexpr (sizeof(T) == 2) {
        Carve(xRawBuf_, xElems_ * static_cast<int64_t>(sizeof(T)));
        Carve(xRawFBuf_, srcFloats * static_cast<int64_t>(sizeof(float)));
    } else {
        Carve(xRawBuf_, srcFloats * static_cast<int64_t>(sizeof(float)));
    }
    Carve(loadOffBuf_, shiftCount_ * stageElems_ * static_cast<int64_t>(sizeof(uint32_t)));
    Carve(wBuf_, CeilAlign(wElems_ * static_cast<int64_t>(sizeof(T)), 32));
    if (hasBias_ != 0) {
        Carve(bBuf_, CeilAlign(cOut_ * static_cast<int64_t>(sizeof(float)), 32));
    }
    if (stride_ > 1) {
        Carve(offBuf_, stride_ * rowsPerTask_ * outRow_ * static_cast<int64_t>(sizeof(uint32_t)));
    }

    // Table seeds are scalar writes into UB. The barrier that publishes them goes out while no
    // transfer is in flight, so it does not wait for one. With the host's rows for both tables nothing
    // is seeded, so nothing has to be published and the rows transfer stays in flight.
    if (loadRowElems_ == 0) {
        SeedLoadTables();
    }
    if (stride_ > 1 && phaseRowElems_ == 0) {
        SeedOffsetTable();
    }
    if (loadRowElems_ == 0 || (stride_ > 1 && phaseRowElems_ == 0)) {
        PipeBarrier<PIPE_ALL>();
    }
    // The transfers go out as soon as their buffers exist. The remaining setup and the vector
    // expansions that follow only need vector-pipe barriers and overlap the transfer latency.
    IssueInputs();
    if constexpr (sizeof(T) == 2) {
        Carve(wFBuf_, CeilAlign(wElems_ * static_cast<int64_t>(sizeof(float)), 32));
        Carve(outTBuf_, rowsPerTask_ * outRow_ * static_cast<int64_t>(sizeof(T)));
    }
    Carve(xShiftBuf_, shiftCount_ * stageElems_ * static_cast<int64_t>(sizeof(float)));
    Carve(accBuf_, static_cast<int64_t>(banks_) * bankElems_ * static_cast<int64_t>(sizeof(float)));
    if (stride_ > 1) {
        Carve(outFBuf_, rowsPerTask_ * outRow_ * static_cast<int64_t>(sizeof(float)));
    }
    if (loadRowElems_ > 0) {
        // The rows were the first transfer out, so they arrive while w, b and x are still on the way.
        WaitFlag<HardEvent::MTE2_V>(evM2V_);
        ExpandTables();
    } else {
        ExpandLoadTables();
    }
    if (stride_ > 1 && phaseRowElems_ == 0) {
        ExpandOffsetTable();
    }
}

// The host's table rows travel with w and the first x: one block transfer of the used part of the array,
// issued before anything else, with an MTE2_V flag right behind it, so that the table expansions can run
// before w and x have arrived.
template <typename T>
__aicore__ inline void ConvTranspose2DTiny<T>::IssueRows()
{
    GlobalTensor<int32_t> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rowAddr_), static_cast<uint64_t>(rowInts_));
    DataCopy(rowBuf_.Get<int32_t>(), g, static_cast<uint32_t>(rowInts_));
    SetFlag<HardEvent::MTE2_V>(evM2V_);
}

// Gather table from the contiguous fp32 copy of x into one shifted buffer per distinct column
// shift: row ih of buffer g takes x[ci][ih][j - g] at column j, so column j is already the compact
// output column iw + g. Columns outside x or the compact width gather a zero sentinel.
template <typename T>
__aicore__ inline void ConvTranspose2DTiny<T>::SeedLoadTables()
{
    LocalTensor<int32_t> offInt = loadOffBuf_.Get<int32_t>();
    const int32_t zeroOff = static_cast<int32_t>(xElems_ * static_cast<int64_t>(sizeof(float)));
    for (int32_t sh = 0; sh < shiftCount_; ++sh) {
        if (!shiftValid_[sh]) {
            continue;
        }
        const int64_t g = shiftG_[sh];
        const int64_t base = static_cast<int64_t>(sh) * stageElems_;
        for (int64_t j = 0; j < lr_; ++j) {
            const int64_t iw = j - g;
            const bool inRange = (iw >= 0) && (iw < wIn_) && (j < qw_);
            offInt.SetValue(
                base + j, inRange ? static_cast<int32_t>(iw * static_cast<int64_t>(sizeof(float))) : zeroOff);
        }
    }
}

// Row r (over all ci and ih) is row 0 moved by r * wIn: x is contiguous NCHW.
template <typename T>
__aicore__ inline void ConvTranspose2DTiny<T>::ExpandLoadTables()
{
    LocalTensor<int32_t> offInt = loadOffBuf_.Get<int32_t>();
    for (int32_t sh = 0; sh < shiftCount_; ++sh) {
        if (!shiftValid_[sh]) {
            continue;
        }
        const int64_t base = static_cast<int64_t>(sh) * stageElems_;
        int64_t filled = lr_;
        while (filled < stageElems_) {
            const int64_t rem = stageElems_ - filled;
            const int64_t chunk = (rem < filled) ? rem : filled;
            Adds(offInt[base + filled], offInt[base],
                static_cast<int32_t>((filled / lr_) * wIn_ * static_cast<int64_t>(sizeof(float))),
                static_cast<int32_t>(chunk));
            PipeBarrier<PIPE_V>();
            filled += chunk;
        }
    }
}

// Byte offsets into one task's accumulator, laid out as [bucket][compact row][padded column]:
// output row oh = stride * q + r reads bucket (r, ow % stride), row q, column ow / stride.
// The table holds rowsPerTask_ rows per phase, starting at the task's own first row.
template <typename T>
__aicore__ inline void ConvTranspose2DTiny<T>::SeedOffsetTable()
{
    LocalTensor<int32_t> offInt = offBuf_.Get<int32_t>();
    const int64_t period = stride_ * 8;
    const int64_t first = (period < wOut_) ? period : wOut_;
    for (int64_t r = 0; r < stride_; ++r) {
        const int64_t base = r * rowsPerTask_ * outRow_;
        for (int64_t ow = 0; ow < first; ++ow) {
            offInt.SetValue(
                base + ow,
                static_cast<int32_t>(((r * stride_ + ow % stride_) * rowsPerTask_ * lr_ + ow / stride_) *
                    static_cast<int64_t>(sizeof(float))));
        }
        // Every row is derived from row 0, so only row 0 needs its padding columns zeroed.
        for (int64_t ow = wOut_; ow < outRow_; ++ow) {
            offInt.SetValue(base + ow, 0);
        }
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DTiny<T>::ExpandOffsetTable()
{
    LocalTensor<int32_t> offInt = offBuf_.Get<int32_t>();
    const int64_t period = stride_ * 8;
    for (int64_t r = 0; r < stride_; ++r) {
        const int64_t base = r * rowsPerTask_ * outRow_;
        int64_t filled = period;
        while (filled < wOut_) {
            const int64_t rem = wOut_ - filled;
            const int64_t chunk = (rem < filled) ? rem : filled;
            Adds(offInt[base + filled], offInt[base], static_cast<int32_t>(filled / stride_ * static_cast<int64_t>(sizeof(float))),
                static_cast<int32_t>(chunk));
            PipeBarrier<PIPE_V>();
            filled += chunk;
        }
        // The rows are derived from row 0 and written to disjoint ranges.
        for (int64_t q = 1; q < rowsPerTask_; ++q) {
            Adds(offInt[base + q * outRow_], offInt[base],
                static_cast<int32_t>(q * lr_ * static_cast<int64_t>(sizeof(float))), static_cast<int32_t>(outRow_));
        }
    }
    PipeBarrier<PIPE_V>();
}

// Starts the transfers of w, b and the first x. Completion is only waited for in Process().
template <typename T>
__aicore__ inline void ConvTranspose2DTiny<T>::IssueInputs()
{
    LocalTensor<T> wLocal = wBuf_.Get<T>();
    DataCopyExtParams copyWParams{1, static_cast<uint32_t>(wElems_ * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padWParams{false, 0, 0, static_cast<T>(0)};
    DataCopyPad(wLocal, wGm_, copyWParams, padWParams);
    if (hasBias_ != 0) {
        DataCopyExtParams copyBParams{1, static_cast<uint32_t>(cOut_ * static_cast<int64_t>(sizeof(float))), 0, 0, 0};
        DataCopyPadExtParams<float> padBParams{false, 0, 0, 0.0f};
        DataCopyPad(bBuf_.Get<float>(), bGm_, copyBParams, padBParams);
    }
    // The first task's x shares the MTE2 queue with w and b, so its latency hides behind them.
    const int64_t coreIdx = static_cast<int64_t>(GetBlockIdx());
    if (coreIdx < totalTasks_) {
        IssueX(coreIdx / tasksPerPair_ / cOut_);
    }
}

// Starts the one contiguous transfer that brings x[nIdx] in; the tail pad keeps xElems_ 32-byte
// aligned. Completion is only waited for in PrepareX().
template <typename T>
__aicore__ inline void ConvTranspose2DTiny<T>::IssueX(int64_t nIdx)
{
    const uint32_t padElems = static_cast<uint32_t>(xElems_ - xTotal_);
    DataCopyExtParams copyInParams{1, static_cast<uint32_t>(xTotal_ * static_cast<int64_t>(sizeof(T))), 0, 0, 0};
    DataCopyPadExtParams<T> padInParams{padElems > 0, 0, static_cast<uint8_t>(padElems), static_cast<T>(0)};
    // No vector op may still be reading the buffers the transfer overwrites.
    SetFlag<HardEvent::V_MTE2>(evVM2_);
    WaitFlag<HardEvent::V_MTE2>(evVM2_);
    DataCopyPad(xRawBuf_.Get<T>(), xGm_[nIdx * xBatchStride_], copyInParams, padInParams);
    pendingN_ = nIdx;
}

// With the host's rows: row 0 of every valid shift table is the host's row, the other rows follow by
// doubling; the output-phase tables start from the host's row 0 in the same way, every phase per step.
template <typename T>
__aicore__ inline void ConvTranspose2DTiny<T>::ExpandTables()
{
    LocalTensor<int32_t> offInt = loadOffBuf_.Get<int32_t>();
    LocalTensor<int32_t> rows = rowBuf_.Get<int32_t>();
    for (int32_t sh = 0; sh < shiftCount_; ++sh) {
        if (!shiftValid_[sh]) {
            continue;
        }
        Adds(offInt[static_cast<int64_t>(sh) * stageElems_], rows[static_cast<int64_t>(sh) * lr_],
            static_cast<int32_t>(0), static_cast<int32_t>(lr_));
    }
    // The doubling below reads row 0 and its own earlier rows back; one step covers every shift, so
    // the shifts share a barrier.
    PipeBarrier<PIPE_V>();
    int64_t filled = lr_;
    while (filled < stageElems_) {
        const int64_t rem = stageElems_ - filled;
        const int64_t chunk = (rem < filled) ? rem : filled;
        // Row 0 holds the first lr_ entries, every other row is row 0 moved by its row index.
        const int32_t add = static_cast<int32_t>((filled / lr_) * wIn_ * static_cast<int64_t>(sizeof(float)));
        for (int32_t sh = 0; sh < shiftCount_; ++sh) {
            if (!shiftValid_[sh]) {
                continue;
            }
            const int64_t base = static_cast<int64_t>(sh) * stageElems_;
            Adds(offInt[base + filled], offInt[base], add, static_cast<int32_t>(chunk));
        }
        PipeBarrier<PIPE_V>();
        filled += chunk;
    }
    if (stride_ > 1 && phaseRowElems_ > 0) {
        LocalTensor<int32_t> phaseOff = offBuf_.Get<int32_t>();
        const int64_t rowInts = static_cast<int64_t>(rowsPerTask_) * outRow_;
        for (int64_t r = 0; r < stride_; ++r) {
            Adds(phaseOff[r * rowInts], rows[loadRowElems_ + r * outRow_], static_cast<int32_t>(0),
                static_cast<int32_t>(outRow_));
        }
        PipeBarrier<PIPE_V>();
        for (int64_t q = 1; q < rowsPerTask_; ++q) {
            // The rows are derived from row 0 and written to disjoint ranges.
            for (int64_t r = 0; r < stride_; ++r) {
                Adds(phaseOff[r * rowInts + q * outRow_], phaseOff[r * rowInts],
                    static_cast<int32_t>(q * lr_ * static_cast<int64_t>(sizeof(float))),
                    static_cast<int32_t>(outRow_));
            }
        }
        PipeBarrier<PIPE_V>();
    }
}

// Waits for the x transfer, then builds the zero region and the shifted fp32 buffers.
template <typename T>
__aicore__ inline void ConvTranspose2DTiny<T>::PrepareX()
{
    SetFlag<HardEvent::MTE2_V>(evM2V_);
    WaitFlag<HardEvent::MTE2_V>(evM2V_);

    LocalTensor<float> xSrc;
    if constexpr (sizeof(T) == 2) {
        LocalTensor<T> xRaw = xRawBuf_.Get<T>();
        xSrc = xRawFBuf_.Get<float>();
        Duplicate(xSrc[xElems_], 0.0f, static_cast<int32_t>(xTotal_ + 8));
        Cast(xSrc, xRaw, RoundMode::CAST_NONE, static_cast<int32_t>(xElems_));
    } else {
        xSrc = xRawBuf_.Get<float>();
        Duplicate(xSrc[xElems_], 0.0f, static_cast<int32_t>(xTotal_ + 8));
    }
    PipeBarrier<PIPE_V>();
    LocalTensor<float> xShift = xShiftBuf_.Get<float>();
    LocalTensor<uint32_t> off = loadOffBuf_.Get<uint32_t>();
    for (int32_t sh = 0; sh < shiftCount_; ++sh) {
        if (!shiftValid_[sh]) {
            continue;
        }
        Gather(xShift[static_cast<int64_t>(sh) * stageElems_], xSrc, off[static_cast<int64_t>(sh) * stageElems_], 0U,
            static_cast<uint32_t>(stageElems_));
        PipeBarrier<PIPE_V>();
    }
    pendingN_ = -1;
}

template <typename T>
__aicore__ inline float ConvTranspose2DTiny<T>::Weight(int64_t idx)
{
    if constexpr (sizeof(T) == 2) {
        return wFBuf_.Get<float>().GetValue(idx);
    } else {
        return wBuf_.Get<float>().GetValue(idx);
    }
}

// A tap whose range is a whole number of 64-lane repeats needs no mask write, so a task whose
// every tap has such a range runs its loop in normal mask mode (TapLoop<true>).
template <typename T>
__aicore__ inline void ConvTranspose2DTiny<T>::ComputeTask(int64_t coIdx, int64_t qLo, int64_t qHi)
{
    SetFlag<HardEvent::MTE3_V>(evM3V_);
    WaitFlag<HardEvent::MTE3_V>(evM3V_);

    // A repeat count has to fit the instruction: at most 255 repeats of a tap.
    bool allAligned = qh_ * lr_ <= 255 * 64;
    for (int64_t kh = 0; allAligned && kh < kH_; ++kh) {
        const int64_t g = FloorDiv(kh * dilation_ - padding_, stride_);
        int64_t lo = (g > 0) ? g : 0;
        int64_t hi = (hIn_ + g < qh_) ? hIn_ + g : qh_;
        if (lo < qLo) {
            lo = qLo;
        }
        if (hi > qHi) {
            hi = qHi;
        }
        if (hi > lo && (((hi - lo) * lr_) & 63) != 0) {
            allAligned = false;
        }
    }
    if (allAligned) {
        TapLoop<true>(coIdx, qLo, qHi);
    } else {
        TapLoop<false>(coIdx, qLo, qHi);
    }
}

// Compact rows [qLo, qHi) of (n, coIdx), all phase buckets. The banks break the read-after-write
// chain of back-to-back taps: consecutive taps land in different banks and are summed at the end.
// The loop indexes through locals only; the weight and source offsets run by increments.
template <typename T>
template <bool kRepeat>
__aicore__ inline void ConvTranspose2DTiny<T>::TapLoop(int64_t coIdx, int64_t qLo, int64_t qHi)
{
    LocalTensor<float> acc = accBuf_.Get<float>();
    LocalTensor<float> xShift = xShiftBuf_.Get<float>();
    const float biasVal = (hasBias_ != 0) ? bBuf_.Get<float>().GetValue(coIdx) : 0.0f;
    Duplicate(acc, biasVal, static_cast<int32_t>(bankElems_));
    if (banks_ > 1) {
        Duplicate(acc[bankElems_], 0.0f, static_cast<int32_t>((banks_ - 1) * bankElems_));
    }
    PipeBarrier<PIPE_V>();

    __ubuf__ float* accBase = TinyAddr(acc);
    __ubuf__ float* xBase = TinyAddr(xShift);
    __ubuf__ float* wTab;
    if constexpr (sizeof(T) == 2) {
        wTab = TinyAddr(wFBuf_.Get<float>());
    } else {
        wTab = TinyAddr(wBuf_.Get<float>());
    }
    // The offsets are 32-bit; 64-bit arithmetic would cost twice per term.
    const int32_t bankMask = static_cast<int32_t>(banks_ - 1);
    const uint32_t bankElems32 = static_cast<uint32_t>(bankElems_);
    const uint32_t wStep32 = static_cast<uint32_t>(cOut_ * kH_ * kW_);
    const uint32_t rowStep32 = static_cast<uint32_t>(hIn_ * lr_);
    if constexpr (!kRepeat) {
        SetMaskCount();
    }
    int32_t slot = 0;
    for (int64_t kh = 0; kh < kH_; ++kh) {
        const int64_t a = kh * dilation_ - padding_;
        const int64_t g = FloorDiv(a, stride_);
        // Compact row q maps to input row ih = q - g, so q >= g keeps ih >= 0.
        int64_t tapLo = (g > 0) ? g : 0;
        int64_t tapHi = (hIn_ + g < qh_) ? hIn_ + g : qh_;
        const int64_t lo = (tapLo > qLo) ? tapLo : qLo;
        if (tapHi > qHi) {
            tapHi = qHi;
        }
        if (tapHi <= lo) {
            continue;
        }
        const int64_t phaseRow = (a - g * stride_) * stride_;
        for (int64_t kw = 0; kw < kW_; ++kw) {
            const int32_t sh = kwShift_[kw];
            if (!shiftValid_[sh]) {
                continue;
            }
            const int64_t g2 = shiftG_[sh];
            const int64_t bucket = phaseRow + (kw * dilation_ - padding_ - g2 * stride_);
            const int64_t dstBase = bucket * rowsPerTask_ * lr_ + (lo - qLo) * lr_;
            const int64_t srcBase = static_cast<int64_t>(sh) * stageElems_ + (lo - g) * lr_;
            const int32_t count = static_cast<int32_t>((tapHi - lo) * lr_);
            const uint32_t dstOff = static_cast<uint32_t>(dstBase);
            uint32_t wOff = static_cast<uint32_t>((coIdx * kH_ + kh) * kW_ + kw);
            uint32_t srcOff = static_cast<uint32_t>(srcBase);
            // Rounds of four taps, one per bank, with the bank addresses fixed for the (kh, kw)
            // group; a round starts in bank 0, so every group does too. Each weight is loaded one
            // tap ahead of its use.
            int64_t ci = 0;
            if (banks_ == 4 && (cIn_ & 3) == 0) {
                __ubuf__ float* const dp0 = accBase + dstOff;
                __ubuf__ float* const dp1 = accBase + dstOff + bankElems32;
                __ubuf__ float* const dp2 = accBase + dstOff + 2 * bankElems32;
                __ubuf__ float* const dp3 = accBase + dstOff + 3 * bankElems32;
                float w0 = wTab[wOff];
                for (;;) {
                    float w1 = wTab[wOff + wStep32];
                    TinyTap<kRepeat>(dp0, xBase + srcOff, w0, count);
                    float w2 = wTab[wOff + 2 * wStep32];
                    TinyTap<kRepeat>(dp1, xBase + srcOff + rowStep32, w1, count);
                    w1 = wTab[wOff + 3 * wStep32];
                    TinyTap<kRepeat>(dp2, xBase + srcOff + 2 * rowStep32, w2, count);
                    TinyTap<kRepeat>(dp3, xBase + srcOff + 3 * rowStep32, w1, count);
                    wOff += 4 * wStep32;
                    srcOff += 4 * rowStep32;
                    ci += 4;
                    PipeBarrier<PIPE_V>();
                    if (ci >= cIn_) {
                        break;
                    }
                    w0 = wTab[wOff];
                }
                slot += static_cast<int32_t>(cIn_);
            }
            for (; ci < cIn_; ++ci) {
                TinyTap<kRepeat>(accBase + dstOff + static_cast<uint32_t>(slot & bankMask) * bankElems32,
                    xBase + srcOff, wTab[wOff], count);
                wOff += wStep32;
                srcOff += rowStep32;
                ++slot;
                if ((slot & bankMask) == 0) {
                    PipeBarrier<PIPE_V>();
                }
            }
        }
    }
    if ((slot & (banks_ - 1)) != 0) {
        PipeBarrier<PIPE_V>();
    }
    if constexpr (!kRepeat) {
        ResetMask();
        SetMaskNorm();
    }
    for (int32_t b = 1; b < banks_; ++b) {
        Add(acc, acc, acc[static_cast<int64_t>(b) * bankElems_], static_cast<int32_t>(bankElems_));
        PipeBarrier<PIPE_V>();
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DTiny<T>::EmitTask(int64_t nIdx, int64_t coIdx, int64_t qLo, int64_t qHi)
{
    LocalTensor<float> acc = accBuf_.Get<float>();
    const int64_t yBase = nIdx * yBatchStride_ + coIdx * yChannelStride_;
    const int64_t rowBytes = wOut_ * static_cast<int64_t>(sizeof(T));
    const uint32_t blockBytes = static_cast<uint32_t>(rowBytes);
    // Gap that follows each padded row in UB, in 32-byte blocks. Rows of one output phase sit
    // stride_ rows apart in GM, and the GM-side stride of DataCopyPad is in bytes.
    const uint32_t srcGap = static_cast<uint32_t>(
        (outRow_ * static_cast<int64_t>(sizeof(T)) - CeilAlign(rowBytes, 32)) / 32);
    const uint32_t dstGap = static_cast<uint32_t>((stride_ - 1) * rowBytes);

    for (int64_t r = 0; r < stride_; ++r) {
        // Output rows of this phase are oh = stride * q + r; only oh < hOut exist.
        const int64_t validRows = FloorDiv(hOut_ - 1 - r, stride_) + 1;
        int64_t qEnd = (validRows < qHi) ? validRows : qHi;
        if (qEnd <= qLo) {
            continue;
        }
        const int32_t count = static_cast<int32_t>((qEnd - qLo) * outRow_);
        LocalTensor<float> srcF;
        if (stride_ == 1) {
            // The task stores its rows from local row 0.
            srcF = acc;
        } else {
            SetFlag<HardEvent::MTE3_V>(evM3V_);
            WaitFlag<HardEvent::MTE3_V>(evM3V_);
            srcF = outFBuf_.Get<float>();
            // Phase table rows are relative to the task's first compact row.
            Gather(srcF, acc, offBuf_.Get<uint32_t>()[r * rowsPerTask_ * outRow_], 0U,
                static_cast<uint32_t>(count));
        }
        if constexpr (sizeof(T) == 2) {
            LocalTensor<T> src = outTBuf_.Get<T>();
            PipeBarrier<PIPE_V>();
            Cast(src, srcF, RoundMode::CAST_RINT, count);
            SetFlag<HardEvent::V_MTE3>(evVM3_);
            WaitFlag<HardEvent::V_MTE3>(evVM3_);
            DataCopyExtParams copyOutParams{static_cast<uint16_t>(qEnd - qLo), blockBytes, srcGap, dstGap, 0};
            DataCopyPad(yGm_[yBase + (stride_ * qLo + r) * wOut_], src, copyOutParams);
        } else {
            SetFlag<HardEvent::V_MTE3>(evVM3_);
            WaitFlag<HardEvent::V_MTE3>(evVM3_);
            DataCopyExtParams copyOutParams{static_cast<uint16_t>(qEnd - qLo), blockBytes, srcGap, dstGap, 0};
            DataCopyPad(yGm_[yBase + (stride_ * qLo + r) * wOut_], srcF, copyOutParams);
        }
    }
}

template <typename T>
__aicore__ inline void ConvTranspose2DTiny<T>::Process()
{
    SetFlag<HardEvent::MTE2_S>(evM2S_);
    WaitFlag<HardEvent::MTE2_S>(evM2S_);
    if constexpr (sizeof(T) == 2) {
        SetFlag<HardEvent::MTE2_V>(evM2V_);
        WaitFlag<HardEvent::MTE2_V>(evM2V_);
        Cast(wFBuf_.Get<float>(), wBuf_.Get<T>(), RoundMode::CAST_NONE, static_cast<int32_t>(wElems_));
        PipeBarrier<PIPE_V>();
    }

    int64_t readyN = -1;
    for (int64_t task = GetBlockIdx(); task < totalTasks_; task += usedCoreNum_) {
        const int64_t pair = task / tasksPerPair_;
        const int64_t qLo = (task - pair * tasksPerPair_) * rowsPerTask_;
        int64_t qHi = (qLo + rowsPerTask_ < qh_) ? qLo + rowsPerTask_ : qh_;
        if (qLo >= qh_) {
            continue;
        }
        const int64_t nIdx = pair / cOut_;
        const int64_t coIdx = pair - nIdx * cOut_;
        if (nIdx != readyN) {
            if (pendingN_ != nIdx) {
                IssueX(nIdx);
            }
            PrepareX();
            readyN = nIdx;
        }
        ComputeTask(coIdx, qLo, qHi);
        EmitTask(nIdx, coIdx, qLo, qHi);
    }
}

} // namespace NsConvTranspose2D
#endif // CONVTRANSPOSE2D_H
