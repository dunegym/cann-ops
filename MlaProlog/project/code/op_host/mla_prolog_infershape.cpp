/*!
 * \file mla_prolog_infershape.cpp
 * \brief MlaProlog 算子形状推导实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeMlaProlog(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* tokenXShape = context->GetInputShape(0);   // [T, He]
    const gert::Shape* wUqQrShape = context->GetInputShape(2);    // [Hcq, N*(D+Dr)]
    const gert::Shape* wUkShape = context->GetInputShape(3);      // [N, D, Hckv]
    const gert::Shape* kvCacheShape = context->GetInputShape(9);  // [BlockNum, BlockSize, Nkv, Hckv]
    const gert::Shape* krCacheShape = context->GetInputShape(10); // [BlockNum, BlockSize, Nkv, Dr]
    if (tokenXShape == nullptr || wUqQrShape == nullptr || wUkShape == nullptr ||
        kvCacheShape == nullptr || krCacheShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (tokenXShape->GetDimNum() != 2 || wUqQrShape->GetDimNum() != 2 || wUkShape->GetDimNum() != 3 ||
        kvCacheShape->GetDimNum() != 4 || krCacheShape->GetDimNum() != 4) {
        return ge::GRAPH_FAILED;
    }

    const int64_t t = tokenXShape->GetDim(0);
    const int64_t n = wUkShape->GetDim(0);
    const int64_t d = wUkShape->GetDim(1);
    const int64_t hckv = wUkShape->GetDim(2);
    if (n <= 0 || d <= 0 || hckv <= 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t dr = wUqQrShape->GetDim(1) / n - d;
    if (dr <= 0) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* queryShape = context->GetOutputShape(0);          // [T, N, Hckv]
    gert::Shape* queryRopeShape = context->GetOutputShape(1);      // [T, N, Dr]
    gert::Shape* kvUpdatedShape = context->GetOutputShape(2);      // [BlockNum, BlockSize, Nkv, Hckv]
    gert::Shape* krUpdatedShape = context->GetOutputShape(3);      // [BlockNum, BlockSize, Nkv, Dr]
    if (queryShape == nullptr || queryRopeShape == nullptr ||
        kvUpdatedShape == nullptr || krUpdatedShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    queryShape->SetDimNum(3);
    queryShape->SetDim(0, t);
    queryShape->SetDim(1, n);
    queryShape->SetDim(2, hckv);

    queryRopeShape->SetDimNum(3);
    queryRopeShape->SetDim(0, t);
    queryRopeShape->SetDim(1, n);
    queryRopeShape->SetDim(2, dr);

    *kvUpdatedShape = *kvCacheShape;
    *krUpdatedShape = *krCacheShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlaProlog).InferShape(InferShapeMlaProlog);

} // namespace ops
