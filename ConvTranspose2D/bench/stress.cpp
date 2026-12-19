// Replay-stress harness: runs the listed cases in the given order, over and over, on one stream.
// Each launch is bounded by a sync timeout so a stalled kernel is reported instead of hanging.
//
// Usage: stress <cases.txt> <rounds>
// Case line format is the same as run_npu_test.py writes (paths are ignored, inputs are not uploaded).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnn_conv_transpose2_d.h"

#define CHECK_ACL(expr)                                                                     \
    do {                                                                                    \
        aclError _ret = (expr);                                                             \
        if (_ret != ACL_SUCCESS) {                                                          \
            std::cerr << "ACL error " << _ret << " at line " << __LINE__ << std::endl;      \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

struct CaseSpec {
    std::string name;
    std::string dtype;
    int32_t hasBias = 0;
    int64_t n = 0;
    int64_t cIn = 0;
    int64_t hIn = 0;
    int64_t wIn = 0;
    int64_t cOut = 0;
    int64_t kH = 0;
    int64_t kW = 0;
    int64_t stride = 1;
    int64_t padding = 0;
    int64_t outputPadding = 0;
    int64_t dilation = 1;
};

static std::vector<int64_t> MakeStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return strides;
}

static int RunOne(const CaseSpec& cs, aclrtStream stream, int64_t round)
{
    const aclDataType dt = (cs.dtype == "fp16") ? ACL_FLOAT16 : ACL_FLOAT;
    const size_t elemBytes = (cs.dtype == "fp16") ? 2 : 4;
    const int64_t hOut = (cs.hIn - 1) * cs.stride - 2 * cs.padding + cs.dilation * (cs.kH - 1) + cs.outputPadding + 1;
    const int64_t wOut = (cs.wIn - 1) * cs.stride - 2 * cs.padding + cs.dilation * (cs.kW - 1) + cs.outputPadding + 1;

    std::vector<int64_t> xShape = {cs.n, cs.cIn, cs.hIn, cs.wIn};
    std::vector<int64_t> wShape = {cs.cIn, cs.cOut, cs.kH, cs.kW};
    std::vector<int64_t> bShape = {cs.cOut};
    std::vector<int64_t> yShape = {cs.n, cs.cOut, hOut, wOut};

    const size_t xBytes = static_cast<size_t>(cs.n * cs.cIn * cs.hIn * cs.wIn) * elemBytes;
    const size_t wBytes = static_cast<size_t>(cs.cIn * cs.cOut * cs.kH * cs.kW) * elemBytes;
    const size_t bBytes = static_cast<size_t>(cs.cOut) * sizeof(float);
    const size_t yBytes = static_cast<size_t>(cs.n * cs.cOut * hOut * wOut) * elemBytes;

    void* xDev = nullptr;
    void* wDev = nullptr;
    void* bDev = nullptr;
    void* yDev = nullptr;
    aclError ret = ACL_SUCCESS;
    ret = aclrtMalloc(&xDev, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) { std::cerr << "malloc x " << ret << std::endl; return 2; }
    ret = aclrtMalloc(&wDev, wBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    ret = aclrtMalloc(&yDev, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(xDev, xBytes, 0x3C, xBytes);
    aclrtMemset(wDev, wBytes, 0x34, wBytes);
    aclrtMemset(yDev, yBytes, 0xA5, yBytes);
    if (cs.hasBias != 0) {
        aclrtMalloc(&bDev, bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMemset(bDev, bBytes, 0, bBytes);
    }

    auto xStrides = MakeStrides(xShape);
    auto wStrides = MakeStrides(wShape);
    auto bStrides = MakeStrides(bShape);
    auto yStrides = MakeStrides(yShape);
    aclTensor* xTensor = aclCreateTensor(
        xShape.data(), xShape.size(), dt, xStrides.data(), 0, ACL_FORMAT_ND, xShape.data(), xShape.size(), xDev);
    aclTensor* wTensor = aclCreateTensor(
        wShape.data(), wShape.size(), dt, wStrides.data(), 0, ACL_FORMAT_ND, wShape.data(), wShape.size(), wDev);
    aclTensor* bTensor = (cs.hasBias != 0)
        ? aclCreateTensor(bShape.data(), bShape.size(), ACL_FLOAT, bStrides.data(), 0, ACL_FORMAT_ND, bShape.data(), bShape.size(), bDev)
        : nullptr;
    aclTensor* yTensor = aclCreateTensor(
        yShape.data(), yShape.size(), dt, yStrides.data(), 0, ACL_FORMAT_ND, yShape.data(), yShape.size(), yDev);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnConvTranspose2DGetWorkspaceSize(
        xTensor, wTensor, bTensor, cs.stride, cs.padding, cs.outputPadding, cs.dilation, yTensor, &workspaceSize, &executor);
    if (ret != ACL_SUCCESS) {
        std::cerr << "GetWorkspaceSize " << ret << std::endl;
        return 2;
    }
    void* workspaceDev = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspaceDev, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    ret = aclnnConvTranspose2D(workspaceDev, workspaceSize, executor, stream);
    if (ret != ACL_SUCCESS) {
        std::cerr << "launch " << ret << std::endl;
        return 2;
    }
    ret = aclrtSynchronizeStreamWithTimeout(stream, 5000);
    if (ret != ACL_SUCCESS) {
        std::cout << "STALL round=" << round << " case=" << cs.name << " sync ret=" << ret
                  << " blockHintWs=" << workspaceSize << std::endl;
        std::cout.flush();
        return 3;
    }

    if (workspaceDev != nullptr) {
        aclrtFree(workspaceDev);
    }
    aclDestroyTensor(xTensor);
    aclDestroyTensor(wTensor);
    if (bTensor != nullptr) {
        aclDestroyTensor(bTensor);
    }
    aclDestroyTensor(yTensor);
    aclrtFree(xDev);
    aclrtFree(wDev);
    if (bDev != nullptr) {
        aclrtFree(bDev);
    }
    aclrtFree(yDev);
    return 0;
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <cases.txt> <rounds>" << std::endl;
        return 1;
    }
    std::ifstream ifs(argv[1]);
    if (!ifs.is_open()) {
        std::cerr << "Cannot open " << argv[1] << std::endl;
        return 1;
    }
    std::vector<CaseSpec> cases;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream iss(line);
        CaseSpec cs;
        if (!(iss >> cs.name >> cs.dtype >> cs.hasBias >> cs.n >> cs.cIn >> cs.hIn >> cs.wIn >> cs.cOut >> cs.kH >> cs.kW >>
                  cs.stride >> cs.padding >> cs.outputPadding >> cs.dilation)) {
            std::cerr << "Bad line: " << line << std::endl;
            return 1;
        }
        cases.push_back(cs);
    }
    const int64_t rounds = std::atoll(argv[2]);

    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    for (int64_t r = 0; r < rounds; ++r) {
        for (const auto& cs : cases) {
            const int rc = RunOne(cs, stream, r);
            if (rc != 0) {
                std::cout << "ABORT round=" << r << " case=" << cs.name << " rc=" << rc << std::endl;
                aclrtDestroyStream(stream);
                aclrtResetDevice(0);
                aclFinalize();
                return rc;
            }
        }
        std::cout << "round " << r << " ok" << std::endl;
        std::cout.flush();
    }
    std::cout << "ALL_OK rounds=" << rounds << " cases=" << cases.size() << std::endl;
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
