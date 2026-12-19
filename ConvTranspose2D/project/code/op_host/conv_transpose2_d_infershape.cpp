/*!
 * \file conv_transpose2_d_infershape.cpp
 * \brief ConvTranspose2D 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeConvTranspose2D(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* wShape = context->GetInputShape(1);
    gert::Shape* yShape = context->GetOutputShape(0);
    if (xShape == nullptr || wShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (xShape->GetDimNum() != 4 || wShape->GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }

    const int64_t n = xShape->GetDim(0);
    const int64_t cIn = xShape->GetDim(1);
    const int64_t hIn = xShape->GetDim(2);
    const int64_t wIn = xShape->GetDim(3);
    const int64_t wCin = wShape->GetDim(0);
    const int64_t cOut = wShape->GetDim(1);
    const int64_t kH = wShape->GetDim(2);
    const int64_t kW = wShape->GetDim(3);

    if (n <= 0 || cIn <= 0 || hIn <= 0 || wIn <= 0 || cOut <= 0 || kH <= 0 || kW <= 0 || wCin != cIn) {
        return ge::GRAPH_FAILED;
    }

    int64_t stride = 1;
    int64_t padding = 0;
    int64_t outputPadding = 0;
    int64_t dilation = 1;
    const auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        if (attrs->GetInt(0) != nullptr) {
            stride = *attrs->GetInt(0);
        }
        if (attrs->GetInt(1) != nullptr) {
            padding = *attrs->GetInt(1);
        }
        if (attrs->GetInt(2) != nullptr) {
            outputPadding = *attrs->GetInt(2);
        }
        if (attrs->GetInt(3) != nullptr) {
            dilation = *attrs->GetInt(3);
        }
    }

    if (stride <= 0 || dilation <= 0 || padding < 0 || outputPadding < 0) {
        return ge::GRAPH_FAILED;
    }

    const int64_t hOut = (hIn - 1) * stride - 2 * padding + dilation * (kH - 1) + outputPadding + 1;
    const int64_t wOut = (wIn - 1) * stride - 2 * padding + dilation * (kW - 1) + outputPadding + 1;
    if (hOut <= 0 || wOut <= 0) {
        return ge::GRAPH_FAILED;
    }

    yShape->SetDimNum(4);
    yShape->SetDim(0, n);
    yShape->SetDim(1, cOut);
    yShape->SetDim(2, hOut);
    yShape->SetDim(3, wOut);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConvTranspose2D).InferShape(InferShapeConvTranspose2D);

} // namespace ops
