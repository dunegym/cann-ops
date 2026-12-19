/*!
 * \file test_mla_prolog.cpp
 * \brief MlaProlog 算子 kernel UT 测试
 * 
 * 独立运行，直接构造 tilingData，不依赖 op_host UT
 */

#include "mla_prolog_tiling.h"
#include "../../../op_kernel/mla_prolog.cpp"

#include <array>
#include <vector>
#include <iostream>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace std;

static uint16_t FloatToHalf(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xff) - 127 + 15;
    uint32_t mant = (bits >> 13) & 0x3ff;
    if (exp <= 0) return sign;
    if (exp >= 31) return sign | 0x7c00;
    return sign | (exp << 10) | mant;
}

static uint16_t FloatToBFloat16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));
    return (uint16_t)(bits >> 16);
}

class MlaPrologKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "MlaPrologKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "MlaPrologKernelTest TearDown" << endl;
    }
};

TEST_F(MlaPrologKernelTest, test_kernel_run)
{
    constexpr size_t size = 50176;
    constexpr size_t tilingDataSize = sizeof(MlaPrologTilingData);
    constexpr uint32_t numBlocks = 1;

    constexpr size_t token_xByteSize = 50176 * 2;
    constexpr size_t weight_dqByteSize = 11010048 * 2;
    constexpr size_t weight_uq_qrByteSize = 196608 * 2;
    constexpr size_t weight_ukByteSize = 32768 * 2;
    constexpr size_t weight_dkv_krByteSize = 4128768 * 2;
    constexpr size_t rmsnorm_gamma_cqByteSize = 1536 * 2;
    constexpr size_t rmsnorm_gamma_ckvByteSize = 512 * 2;
    constexpr size_t rope_sinByteSize = 448 * 2;
    constexpr size_t rope_cosByteSize = 448 * 2;
    constexpr size_t kv_cacheByteSize = 8192 * 2;
    constexpr size_t kr_cacheByteSize = 1024 * 2;
    constexpr size_t cache_indexByteSize = 7 * 8;
    constexpr size_t queryByteSize = 3584 * 2;
    constexpr size_t query_ropeByteSize = 448 * 2;
    constexpr size_t kv_cache_updatedByteSize = 8192 * 2;
    constexpr size_t kr_cache_updatedByteSize = 1024 * 2;
    std::vector<uint8_t> token_xHost(token_xByteSize);
    std::vector<uint8_t> weight_dqHost(weight_dqByteSize);
    std::vector<uint8_t> weight_uq_qrHost(weight_uq_qrByteSize);
    std::vector<uint8_t> weight_ukHost(weight_ukByteSize);
    std::vector<uint8_t> weight_dkv_krHost(weight_dkv_krByteSize);
    std::vector<uint8_t> rmsnorm_gamma_cqHost(rmsnorm_gamma_cqByteSize);
    std::vector<uint8_t> rmsnorm_gamma_ckvHost(rmsnorm_gamma_ckvByteSize);
    std::vector<uint8_t> rope_sinHost(rope_sinByteSize);
    std::vector<uint8_t> rope_cosHost(rope_cosByteSize);
    std::vector<uint8_t> kv_cacheHost(kv_cacheByteSize);
    std::vector<uint8_t> kr_cacheHost(kr_cacheByteSize);
    std::vector<uint8_t> cache_indexHost(cache_indexByteSize);
    std::vector<uint8_t> queryHost(queryByteSize);
    std::vector<uint8_t> query_ropeHost(query_ropeByteSize);
    std::vector<uint8_t> kv_cache_updatedHost(kv_cache_updatedByteSize);
    std::vector<uint8_t> kr_cache_updatedHost(kr_cache_updatedByteSize);
    
    
    ASSERT_NE(std::getenv("SAMPLE_DIR"), nullptr);
    const std::string root = std::getenv("SAMPLE_DIR");
    uint8_t* token_x = (uint8_t*)AscendC::GmAlloc(token_xByteSize);
    uint8_t* weight_dq = (uint8_t*)AscendC::GmAlloc(weight_dqByteSize);
    uint8_t* weight_uq_qr = (uint8_t*)AscendC::GmAlloc(weight_uq_qrByteSize);
    uint8_t* weight_uk = (uint8_t*)AscendC::GmAlloc(weight_ukByteSize);
    uint8_t* weight_dkv_kr = (uint8_t*)AscendC::GmAlloc(weight_dkv_krByteSize);
    uint8_t* rmsnorm_gamma_cq = (uint8_t*)AscendC::GmAlloc(rmsnorm_gamma_cqByteSize);
    uint8_t* rmsnorm_gamma_ckv = (uint8_t*)AscendC::GmAlloc(rmsnorm_gamma_ckvByteSize);
    uint8_t* rope_sin = (uint8_t*)AscendC::GmAlloc(rope_sinByteSize);
    uint8_t* rope_cos = (uint8_t*)AscendC::GmAlloc(rope_cosByteSize);
    uint8_t* kv_cache = (uint8_t*)AscendC::GmAlloc(kv_cacheByteSize);
    uint8_t* kr_cache = (uint8_t*)AscendC::GmAlloc(kr_cacheByteSize);
    uint8_t* cache_index = (uint8_t*)AscendC::GmAlloc(cache_indexByteSize);
    uint8_t* query = (uint8_t*)AscendC::GmAlloc(queryByteSize);
    uint8_t* query_rope = (uint8_t*)AscendC::GmAlloc(query_ropeByteSize);
    uint8_t* kv_cache_updated = (uint8_t*)AscendC::GmAlloc(kv_cache_updatedByteSize);
    uint8_t* kr_cache_updated = (uint8_t*)AscendC::GmAlloc(kr_cache_updatedByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    
    { std::ifstream f(root + "/input/token_x.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(token_x), 100352); ASSERT_EQ(f.gcount(), 100352); }
    { std::ifstream f(root + "/input/weight_dq.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(weight_dq), 22020096); ASSERT_EQ(f.gcount(), 22020096); }
    { std::ifstream f(root + "/input/weight_uq_qr.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(weight_uq_qr), 393216); ASSERT_EQ(f.gcount(), 393216); }
    { std::ifstream f(root + "/input/weight_uk.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(weight_uk), 65536); ASSERT_EQ(f.gcount(), 65536); }
    { std::ifstream f(root + "/input/weight_dkv_kr.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(weight_dkv_kr), 8257536); ASSERT_EQ(f.gcount(), 8257536); }
    { std::ifstream f(root + "/input/rmsnorm_gamma_cq.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(rmsnorm_gamma_cq), 3072); ASSERT_EQ(f.gcount(), 3072); }
    { std::ifstream f(root + "/input/rmsnorm_gamma_ckv.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(rmsnorm_gamma_ckv), 1024); ASSERT_EQ(f.gcount(), 1024); }
    { std::ifstream f(root + "/input/rope_sin.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(rope_sin), 896); ASSERT_EQ(f.gcount(), 896); }
    { std::ifstream f(root + "/input/rope_cos.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(rope_cos), 896); ASSERT_EQ(f.gcount(), 896); }
    { std::ifstream f(root + "/input/kv_cache.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(kv_cache), 16384); ASSERT_EQ(f.gcount(), 16384); }
    { std::ifstream f(root + "/input/kr_cache.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(kr_cache), 2048); ASSERT_EQ(f.gcount(), 2048); }
    { std::ifstream f(root + "/input/cache_index.bin", std::ios::binary); ASSERT_TRUE(f.good()); f.read(reinterpret_cast<char*>(cache_index), 56); ASSERT_EQ(f.gcount(), 56); }
    
    // TODO: 以下 tilingData 字段基于初始模板的 TilingData 结构。
    //       修改 TilingData 结构后请更新字段名和赋值：
    //         参考 op_kernel/mla_prolog_tiling_data.h 中的字段定义
    //         参考 op_host/mla_prolog_tiling.cpp 中的 tiling 计算逻辑
    MlaPrologTilingData* tilingData = reinterpret_cast<MlaPrologTilingData*>(tiling);
    tilingData->totalNum = size;
    tilingData->blockFactor = size;
    tilingData->ubFactor = size;
    
    // TODO: tilingKey 应与 op_host/mla_prolog_tiling.cpp 中 SetTilingKey 设置的值一致
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    ICPU_RUN_KF((mla_prolog<0>), numBlocks, token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr, rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos, kv_cache, kr_cache, cache_index, query, query_rope, kv_cache_updated, kr_cache_updated, workspace, tiling);
    
    // 将动态输出的 packed buffer 拆回 individual buffers
    
    
    // 将 output 数据保存到 bin 文件供 compare_data.py 比对
    memcpy(queryHost.data(), query, queryByteSize);
    { std::ofstream _ofs((root + "/output/query.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(queryHost.data()), queryByteSize); }
    memcpy(query_ropeHost.data(), query_rope, query_ropeByteSize);
    { std::ofstream _ofs((root + "/output/query_rope.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(query_ropeHost.data()), query_ropeByteSize); }
    memcpy(kv_cache_updatedHost.data(), kv_cache_updated, kv_cache_updatedByteSize);
    { std::ofstream _ofs((root + "/output/kv_cache_updated.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(kv_cache_updatedHost.data()), kv_cache_updatedByteSize); }
    memcpy(kr_cache_updatedHost.data(), kr_cache_updated, kr_cache_updatedByteSize);
    { std::ofstream _ofs((root + "/output/kr_cache_updated.bin"), std::ios::binary); _ofs.write(reinterpret_cast<const char*>(kr_cache_updatedHost.data()), kr_cache_updatedByteSize); }
    
    AscendC::GmFree(token_x);
    AscendC::GmFree(weight_dq);
    AscendC::GmFree(weight_uq_qr);
    AscendC::GmFree(weight_uk);
    AscendC::GmFree(weight_dkv_kr);
    AscendC::GmFree(rmsnorm_gamma_cq);
    AscendC::GmFree(rmsnorm_gamma_ckv);
    AscendC::GmFree(rope_sin);
    AscendC::GmFree(rope_cos);
    AscendC::GmFree(kv_cache);
    AscendC::GmFree(kr_cache);
    AscendC::GmFree(cache_index);
    AscendC::GmFree(query);
    AscendC::GmFree(query_rope);
    AscendC::GmFree(kv_cache_updated);
    AscendC::GmFree(kr_cache_updated);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
