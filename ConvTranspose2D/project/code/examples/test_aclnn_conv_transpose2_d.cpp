#include "sample_support.h"
#include "aclnn_conv_transpose2_d.h"

int main(int argc, char** argv) {
    try {
        std::string root = argc > 1 ? argv[1] : "../samples/build";
        int device = argc > 2 ? std::stoi(argv[2]) : 0;
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        {
            Tensor input_0_0({1, 4, 8, 8}, ACL_FLOAT, 1024, "x.bin", true, false, root);
            Tensor input_1_0({4, 4, 3, 3}, ACL_FLOAT, 576, "w.bin", true, false, root);
            Tensor input_2_0({4}, ACL_FLOAT, 16, "b.bin", true, false, root);
            Tensor output_0_0({1, 4, 10, 10}, ACL_FLOAT, 1600, "y.bin", false, false, root);
            int64_t attr_0 = 1LL;
            int64_t attr_1 = 0LL;
            int64_t attr_2 = 0LL;
            int64_t attr_3 = 1LL;
            uint64_t size = 0;
            aclOpExecutor* executor = nullptr;
            check(aclnnConvTranspose2DGetWorkspaceSize(
                input_0_0.tensor,
                input_1_0.tensor,
                input_2_0.tensor,
                attr_0,
                attr_1,
                attr_2,
                attr_3,
                output_0_0.tensor,
                &size,
                &executor));
            void* workspace = nullptr;
            if (size)
                check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST));
            check(aclnnConvTranspose2D(workspace, size, executor, stream));
            check(aclrtSynchronizeStream(stream));
            output_0_0.save(root);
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
