#include "sample_support.h"
#include "aclnn_mla_prolog.h"

int main(int argc, char** argv) {
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        {
            Tensor input_0_0({7, 7168}, ACL_BF16, 100352, "token_x.bin", true, false, root);
            Tensor input_1_0({7168, 1536}, ACL_BF16, 22020096, "weight_dq.bin", true, false, root);
            Tensor input_2_0({1536, 128}, ACL_BF16, 393216, "weight_uq_qr.bin", true, false, root);
            Tensor input_3_0({1, 64, 512}, ACL_BF16, 65536, "weight_uk.bin", true, false, root);
            Tensor input_4_0({7168, 576}, ACL_BF16, 8257536, "weight_dkv_kr.bin", true, false, root);
            Tensor input_5_0({1536}, ACL_BF16, 3072, "rmsnorm_gamma_cq.bin", true, false, root);
            Tensor input_6_0({512}, ACL_BF16, 1024, "rmsnorm_gamma_ckv.bin", true, false, root);
            Tensor input_7_0({7, 64}, ACL_BF16, 896, "rope_sin.bin", true, false, root);
            Tensor input_8_0({7, 64}, ACL_BF16, 896, "rope_cos.bin", true, false, root);
            Tensor input_9_0({1, 16, 1, 512}, ACL_BF16, 16384, "kv_cache.bin", true, false, root);
            Tensor input_10_0({1, 16, 1, 64}, ACL_BF16, 2048, "kr_cache.bin", true, false, root);
            Tensor input_11_0({7}, ACL_INT64, 56, "cache_index.bin", true, false, root);
            Tensor output_0_0({7, 1, 512}, ACL_BF16, 7168, "query.bin", false, false, root);
            Tensor output_1_0({7, 1, 64}, ACL_BF16, 896, "query_rope.bin", false, false, root);
            Tensor output_2_0(
                {1, 16, 1, 512},
                ACL_BF16,
                16384,
                "kv_cache_updated.bin",
                false,
                false,
                root);
            Tensor output_3_0(
                {1, 16, 1, 64},
                ACL_BF16,
                2048,
                "kr_cache_updated.bin",
                false,
                false,
                root);
            char attr_0[] = "PA_BSND";
            double attr_1 = static_cast<double>(1e-05);
            double attr_2 = static_cast<double>(1e-05);
            uint64_t size = 0;
            aclOpExecutor* executor = nullptr;
            check(aclnnMlaPrologGetWorkspaceSize(
                input_0_0.tensor,
                input_1_0.tensor,
                input_2_0.tensor,
                input_3_0.tensor,
                input_4_0.tensor,
                input_5_0.tensor,
                input_6_0.tensor,
                input_7_0.tensor,
                input_8_0.tensor,
                input_9_0.tensor,
                input_10_0.tensor,
                input_11_0.tensor,
                attr_0,
                attr_1,
                attr_2,
                output_0_0.tensor,
                output_1_0.tensor,
                output_2_0.tensor,
                output_3_0.tensor,
                &size,
                &executor));
            void* workspace = nullptr;
            if (size)
                check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST));
            check(aclnnMlaProlog(workspace, size, executor, stream));
            check(aclrtSynchronizeStream(stream));
            output_0_0.save(root);
            output_1_0.save(root);
            output_2_0.save(root);
            output_3_0.save(root);
            if (workspace)
                check(aclrtFree(workspace));
        }
        check(aclrtDestroyStream(stream));
        check(aclrtResetDevice(device));
        check(aclFinalize());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}
