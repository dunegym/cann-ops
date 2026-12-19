#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "mla_prolog_tiling_data.h"

namespace MlaPrologUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "MlaProlog";

struct MlaPrologTestParam {
    std::string caseName;
    std::initializer_list<int64_t> token_xShape;
    ge::DataType token_xDtype;
    ge::Format token_xFormat;
    std::initializer_list<int64_t> weight_dqShape;
    ge::DataType weight_dqDtype;
    ge::Format weight_dqFormat;
    std::initializer_list<int64_t> weight_uq_qrShape;
    ge::DataType weight_uq_qrDtype;
    ge::Format weight_uq_qrFormat;
    std::initializer_list<int64_t> weight_ukShape;
    ge::DataType weight_ukDtype;
    ge::Format weight_ukFormat;
    std::initializer_list<int64_t> weight_dkv_krShape;
    ge::DataType weight_dkv_krDtype;
    ge::Format weight_dkv_krFormat;
    std::initializer_list<int64_t> rmsnorm_gamma_cqShape;
    ge::DataType rmsnorm_gamma_cqDtype;
    ge::Format rmsnorm_gamma_cqFormat;
    std::initializer_list<int64_t> rmsnorm_gamma_ckvShape;
    ge::DataType rmsnorm_gamma_ckvDtype;
    ge::Format rmsnorm_gamma_ckvFormat;
    std::initializer_list<int64_t> rope_sinShape;
    ge::DataType rope_sinDtype;
    ge::Format rope_sinFormat;
    std::initializer_list<int64_t> rope_cosShape;
    ge::DataType rope_cosDtype;
    ge::Format rope_cosFormat;
    std::initializer_list<int64_t> kv_cacheShape;
    ge::DataType kv_cacheDtype;
    ge::Format kv_cacheFormat;
    std::initializer_list<int64_t> kr_cacheShape;
    ge::DataType kr_cacheDtype;
    ge::Format kr_cacheFormat;
    std::initializer_list<int64_t> cache_indexShape;
    ge::DataType cache_indexDtype;
    ge::Format cache_indexFormat;
    std::initializer_list<int64_t> queryShape;
    ge::DataType queryDtype;
    ge::Format queryFormat;
    std::initializer_list<int64_t> query_ropeShape;
    ge::DataType query_ropeDtype;
    ge::Format query_ropeFormat;
    std::initializer_list<int64_t> kv_cache_updatedShape;
    ge::DataType kv_cache_updatedDtype;
    ge::Format kv_cache_updatedFormat;
    std::initializer_list<int64_t> kr_cache_updatedShape;
    ge::DataType kr_cache_updatedDtype;
    ge::Format kr_cache_updatedFormat;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

// TODO: 以下期望值基于初始模板实现，修改 tiling 逻辑后请更新：
//   expectTilingKey:  参考 op_kernel/mla_prolog_tiling_key.h 和 op_host/mla_prolog_tiling.cpp 中 tilingKey 的逻辑
//   expectTilingData: 参考 op_host/mla_prolog_tiling.cpp 中 TilingData 各字段的赋值
//   expectWorkspaces: 参考 op_host/mla_prolog_tiling.cpp 中 GetWorkspaceSize 的逻辑
static MlaPrologTestParam testCases[] = {
    {"mla_prolog_0", {7, 7168}, ge::DT_BF16, ge::FORMAT_ND, {7168, 1536}, ge::DT_BF16, ge::FORMAT_ND, {1536, 128}, ge::DT_BF16, ge::FORMAT_ND, {1, 64, 512}, ge::DT_BF16, ge::FORMAT_ND, {7168, 576}, ge::DT_BF16, ge::FORMAT_ND, {1536}, ge::DT_BF16, ge::FORMAT_ND, {512}, ge::DT_BF16, ge::FORMAT_ND, {7, 64}, ge::DT_BF16, ge::FORMAT_ND, {7, 64}, ge::DT_BF16, ge::FORMAT_ND, {1, 16, 1, 512}, ge::DT_BF16, ge::FORMAT_ND, {1, 16, 1, 64}, ge::DT_BF16, ge::FORMAT_ND, {7}, ge::DT_INT64, ge::FORMAT_ND, {7, 1, 512}, ge::DT_BF16, ge::FORMAT_ND, {7, 1, 64}, ge::DT_BF16, ge::FORMAT_ND, {1, 16, 1, 512}, ge::DT_BF16, ge::FORMAT_ND, {1, 16, 1, 64}, ge::DT_BF16, ge::FORMAT_ND, "Ascend910B", ge::GRAPH_SUCCESS, 0UL, "0 1 0 ", {0}, 64, 262144, 4096},
};

class MlaPrologTilingTest : public testing::TestWithParam<MlaPrologTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "MlaPrologTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "MlaPrologTilingTest TearDown." << std::endl;
    }
};

struct MlaPrologCompileInfo {} compileInfo;

static void TestOneParamCase(const MlaPrologTestParam &param)
{
    gert::StorageShape token_xShape = {param.token_xShape, param.token_xShape};
    gert::StorageShape weight_dqShape = {param.weight_dqShape, param.weight_dqShape};
    gert::StorageShape weight_uq_qrShape = {param.weight_uq_qrShape, param.weight_uq_qrShape};
    gert::StorageShape weight_ukShape = {param.weight_ukShape, param.weight_ukShape};
    gert::StorageShape weight_dkv_krShape = {param.weight_dkv_krShape, param.weight_dkv_krShape};
    gert::StorageShape rmsnorm_gamma_cqShape = {param.rmsnorm_gamma_cqShape, param.rmsnorm_gamma_cqShape};
    gert::StorageShape rmsnorm_gamma_ckvShape = {param.rmsnorm_gamma_ckvShape, param.rmsnorm_gamma_ckvShape};
    gert::StorageShape rope_sinShape = {param.rope_sinShape, param.rope_sinShape};
    gert::StorageShape rope_cosShape = {param.rope_cosShape, param.rope_cosShape};
    gert::StorageShape kv_cacheShape = {param.kv_cacheShape, param.kv_cacheShape};
    gert::StorageShape kr_cacheShape = {param.kr_cacheShape, param.kr_cacheShape};
    gert::StorageShape cache_indexShape = {param.cache_indexShape, param.cache_indexShape};
    gert::StorageShape queryShape = {param.queryShape, param.queryShape};
    gert::StorageShape query_ropeShape = {param.query_ropeShape, param.query_ropeShape};
    gert::StorageShape kv_cache_updatedShape = {param.kv_cache_updatedShape, param.kv_cache_updatedShape};
    gert::StorageShape kr_cache_updatedShape = {param.kr_cache_updatedShape, param.kr_cache_updatedShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{token_xShape, param.token_xDtype, param.token_xFormat},
        {weight_dqShape, param.weight_dqDtype, param.weight_dqFormat},
        {weight_uq_qrShape, param.weight_uq_qrDtype, param.weight_uq_qrFormat},
        {weight_ukShape, param.weight_ukDtype, param.weight_ukFormat},
        {weight_dkv_krShape, param.weight_dkv_krDtype, param.weight_dkv_krFormat},
        {rmsnorm_gamma_cqShape, param.rmsnorm_gamma_cqDtype, param.rmsnorm_gamma_cqFormat},
        {rmsnorm_gamma_ckvShape, param.rmsnorm_gamma_ckvDtype, param.rmsnorm_gamma_ckvFormat},
        {rope_sinShape, param.rope_sinDtype, param.rope_sinFormat},
        {rope_cosShape, param.rope_cosDtype, param.rope_cosFormat},
        {kv_cacheShape, param.kv_cacheDtype, param.kv_cacheFormat},
        {kr_cacheShape, param.kr_cacheDtype, param.kr_cacheFormat},
        {cache_indexShape, param.cache_indexDtype, param.cache_indexFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{queryShape, param.queryDtype, param.queryFormat},
        {query_ropeShape, param.query_ropeDtype, param.query_ropeFormat},
        {kv_cache_updatedShape, param.kv_cache_updatedDtype, param.kv_cache_updatedFormat},
        {kr_cache_updatedShape, param.kr_cache_updatedDtype, param.kr_cache_updatedFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    attrs_.push_back(gert::TilingContextPara::OpAttr("cache_mode", Ops::Math::AnyValue::CreateFrom<std::string>("PA_BSND")));
    attrs_.push_back(gert::TilingContextPara::OpAttr("rmsnorm_epsilon_cq", Ops::Math::AnyValue::CreateFrom<float>(1e-05)));
    attrs_.push_back(gert::TilingContextPara::OpAttr("rmsnorm_epsilon_ckv", Ops::Math::AnyValue::CreateFrom<float>(1e-05)));
    gert::TilingContextPara tilingContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_,
        attrs_,
        &compileInfo,
        param.maxAIVNum,
        param.ubSize,
        param.tilingDataMaxSize);
    ExecuteTestCase(tilingContextPara, param.status, param.expectTilingKey,
                    param.expectTilingData, param.expectWorkspaces);
}

TEST_P(MlaPrologTilingTest, tiling_test)
{
    const MlaPrologTestParam &param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    MlaPrologTilingTests,
    MlaPrologTilingTest,
    testing::ValuesIn(testCases));

}
