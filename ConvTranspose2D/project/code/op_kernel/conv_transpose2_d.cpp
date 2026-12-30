/*!
 * \file conv_transpose2_d.cpp
 * \brief ConvTranspose2D 算子 kernel 入口
 */

#include "conv_transpose2_d.h"

enum class ConvTranspose2DTilingKey : uint32_t
{
    TILING_KEY_CONVTRANSPOSE2D_MODE_0 = 0,
    TILING_KEY_CONVTRANSPOSE2D_MODE_1 = 1,
    TILING_KEY_CONVTRANSPOSE2D_MODE_2 = 2,
    TILING_KEY_CONVTRANSPOSE2D_MODE_3 = 3,
    TILING_KEY_CONVTRANSPOSE2D_MODE_4 = 4,
    TILING_KEY_CONVTRANSPOSE2D_MODE_5 = 5,
    TILING_KEY_CONVTRANSPOSE2D_MODE_6 = 6,
    TILING_KEY_CONVTRANSPOSE2D_MODE_7 = 7,
};

template <uint32_t schMode>
__global__ __aicore__ void conv_transpose2_d(GM_ADDR x, GM_ADDR w, GM_ADDR b, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ConvTranspose2DTilingData);
    KERNEL_TASK_TYPE(0, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(1, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(2, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(3, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(4, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(5, KERNEL_TYPE_MIX_AIC_1_2);
    KERNEL_TASK_TYPE(6, KERNEL_TYPE_AIV_ONLY);
    KERNEL_TASK_TYPE(7, KERNEL_TYPE_AIV_ONLY);

    if constexpr (schMode == static_cast<uint32_t>(ConvTranspose2DTilingKey::TILING_KEY_CONVTRANSPOSE2D_MODE_6) ||
                  schMode == static_cast<uint32_t>(ConvTranspose2DTilingKey::TILING_KEY_CONVTRANSPOSE2D_MODE_7)) {
        // The tiny schedules are dominated by fixed cost, so they return before the TilingData
        // struct copy below and pull only their own fields out of the tiling buffer.
        NsConvTranspose2D::TinyArgs args;
        NsConvTranspose2D::LoadTinyArgs(tiling, args);
        args.rowAddr = tiling + offsetof(ConvTranspose2DTilingData, tinyRows);
        if constexpr (schMode == static_cast<uint32_t>(ConvTranspose2DTilingKey::TILING_KEY_CONVTRANSPOSE2D_MODE_6)) {
            NsConvTranspose2D::ConvTranspose2DTiny<half> op;
            op.Init(x, w, b, y, args);
            op.Process();
        } else {
            NsConvTranspose2D::ConvTranspose2DTiny<float> op;
            op.Init(x, w, b, y, args);
            op.Process();
        }
        return;
    }

    GET_TILING_DATA_WITH_STRUCT(ConvTranspose2DTilingData, tilingData, tiling);

    if constexpr (schMode == static_cast<uint32_t>(ConvTranspose2DTilingKey::TILING_KEY_CONVTRANSPOSE2D_MODE_0)) {
        NsConvTranspose2D::ConvTranspose2D<half> op;
        op.Init(x, w, b, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ConvTranspose2DTilingKey::TILING_KEY_CONVTRANSPOSE2D_MODE_1)) {
        NsConvTranspose2D::ConvTranspose2D<float> op;
        op.Init(x, w, b, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ConvTranspose2DTilingKey::TILING_KEY_CONVTRANSPOSE2D_MODE_2)) {
        NsConvTranspose2D::ConvTranspose2DCube<half> op;
        op.Init(x, w, b, y, workspace, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ConvTranspose2DTilingKey::TILING_KEY_CONVTRANSPOSE2D_MODE_3)) {
        NsConvTranspose2D::ConvTranspose2DCube<float> op;
        op.Init(x, w, b, y, workspace, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ConvTranspose2DTilingKey::TILING_KEY_CONVTRANSPOSE2D_MODE_4)) {
        NsConvTranspose2D::ConvTranspose2DDirectConv<half> op;
        op.Init(x, w, b, y, workspace, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ConvTranspose2DTilingKey::TILING_KEY_CONVTRANSPOSE2D_MODE_5)) {
        NsConvTranspose2D::ConvTranspose2DDirectConv<float> op;
        op.Init(x, w, b, y, workspace, &tilingData);
        op.Process();
    }
}
