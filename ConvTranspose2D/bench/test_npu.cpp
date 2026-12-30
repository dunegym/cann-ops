#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnn_conv_transpose2_d.h"

#define CHECK_ACL(expr)                                                                 \
    do {                                                                                \
        aclError _ret = (expr);                                                         \
        if (_ret != ACL_SUCCESS) {                                                      \
            std::cerr << "ACL error " << _ret << " at line " << __LINE__ << std::endl;  \
            return 1;                                                                   \
        }                                                                               \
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
    int32_t iters = 10;
    std::string xPath;
    std::string wPath;
    std::string bPath;
    std::string yPath;
};

static std::vector<int64_t> MakeStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return strides;
}

static bool ReadBinary(const std::string& path, std::vector<uint8_t>& out, size_t expectedBytes)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        std::cerr << "Failed to open input binary: " << path << std::endl;
        return false;
    }
    out.resize(expectedBytes);
    ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(expectedBytes));
    return static_cast<size_t>(ifs.gcount()) == expectedBytes;
}

static bool WriteBinary(const std::string& path, const std::vector<uint8_t>& data)
{
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) {
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return ofs.good();
}

static int RunOneCase(const CaseSpec& cs, aclrtStream stream)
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

    std::vector<uint8_t> xHost;
    std::vector<uint8_t> wHost;
    std::vector<uint8_t> bHost;
    if (!ReadBinary(cs.xPath, xHost, xBytes) || !ReadBinary(cs.wPath, wHost, wBytes)) {
        return 1;
    }
    if (cs.hasBias != 0 && !ReadBinary(cs.bPath, bHost, bBytes)) {
        return 1;
    }

    void* xDev = nullptr;
    void* wDev = nullptr;
    void* bDev = nullptr;
    void* yDev = nullptr;
    CHECK_ACL(aclrtMalloc(&xDev, xBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&wDev, wBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMalloc(&yDev, yBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(xDev, xBytes, xHost.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(wDev, wBytes, wHost.data(), wBytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemset(yDev, yBytes, 0x5A, yBytes));

    if (cs.hasBias != 0) {
        CHECK_ACL(aclrtMalloc(&bDev, bBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy(bDev, bBytes, bHost.data(), bBytes, ACL_MEMCPY_HOST_TO_DEVICE));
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
    CHECK_ACL(aclnnConvTranspose2DGetWorkspaceSize(
        xTensor, wTensor, bTensor, cs.stride, cs.padding, cs.outputPadding, cs.dilation, yTensor, &workspaceSize, &executor));

    void* workspaceDev = nullptr;
    if (workspaceSize > 0) {
        CHECK_ACL(aclrtMalloc(&workspaceDev, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // Run 1 + Run 2 for determinism check
    CHECK_ACL(aclnnConvTranspose2D(workspaceDev, workspaceSize, executor, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));
    std::vector<uint8_t> yRun1(yBytes);
    CHECK_ACL(aclrtMemcpy(yRun1.data(), yBytes, yDev, yBytes, ACL_MEMCPY_DEVICE_TO_HOST));

    CHECK_ACL(aclrtMemset(yDev, yBytes, 0xA5, yBytes));
    // Re-create executor per call since aclnn executors are single-use
    aclOpExecutor* executor2 = nullptr;
    uint64_t ws2 = 0;
    CHECK_ACL(aclnnConvTranspose2DGetWorkspaceSize(
        xTensor, wTensor, bTensor, cs.stride, cs.padding, cs.outputPadding, cs.dilation, yTensor, &ws2, &executor2));
    CHECK_ACL(aclnnConvTranspose2D(workspaceDev, workspaceSize, executor2, stream));
    CHECK_ACL(aclrtSynchronizeStream(stream));
    std::vector<uint8_t> yRun2(yBytes);
    CHECK_ACL(aclrtMemcpy(yRun2.data(), yBytes, yDev, yBytes, ACL_MEMCPY_DEVICE_TO_HOST));

    const bool deterministic = (std::memcmp(yRun1.data(), yRun2.data(), yBytes) == 0);
    // CT2D_SAVE_LAST=1 stores the output of the last timed launch instead (trace runs read it).
    const char* saveLast = getenv("CT2D_SAVE_LAST");
    if (saveLast == nullptr && !WriteBinary(cs.yPath, yRun1)) {
        std::cerr << "Failed to write output: " << cs.yPath << std::endl;
        return 1;
    }

    // Warmup & Benchmark
    const int32_t warmup = 3;
    for (int32_t i = 0; i < warmup; ++i) {
        aclOpExecutor* ex = nullptr;
        uint64_t ws = 0;
        CHECK_ACL(aclnnConvTranspose2DGetWorkspaceSize(
            xTensor, wTensor, bTensor, cs.stride, cs.padding, cs.outputPadding, cs.dilation, yTensor, &ws, &ex));
        CHECK_ACL(aclnnConvTranspose2D(workspaceDev, workspaceSize, ex, stream));
    }
    CHECK_ACL(aclrtSynchronizeStream(stream));

    aclrtEvent startEv = nullptr;
    aclrtEvent endEv = nullptr;
    CHECK_ACL(aclrtCreateEvent(&startEv));
    CHECK_ACL(aclrtCreateEvent(&endEv));

    double totalUs = 0.0;
    double minUs = 1e18;
    for (int32_t i = 0; i < cs.iters; ++i) {
        aclOpExecutor* ex = nullptr;
        uint64_t ws = 0;
        CHECK_ACL(aclnnConvTranspose2DGetWorkspaceSize(
            xTensor, wTensor, bTensor, cs.stride, cs.padding, cs.outputPadding, cs.dilation, yTensor, &ws, &ex));
        CHECK_ACL(aclrtRecordEvent(startEv, stream));
        CHECK_ACL(aclnnConvTranspose2D(workspaceDev, workspaceSize, ex, stream));
        CHECK_ACL(aclrtRecordEvent(endEv, stream));
        CHECK_ACL(aclrtSynchronizeEvent(endEv));
        float ms = 0.0f;
        CHECK_ACL(aclrtEventElapsedTime(&ms, startEv, endEv));
        double us = static_cast<double>(ms) * 1000.0;
        totalUs += us;
        minUs = std::min(minUs, us);
    }
    if (saveLast != nullptr) {
        std::vector<uint8_t> yLast(yBytes);
        CHECK_ACL(aclrtMemcpy(yLast.data(), yBytes, yDev, yBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        if (!WriteBinary(cs.yPath, yLast)) {
            std::cerr << "Failed to write output: " << cs.yPath << std::endl;
            return 1;
        }
    }

    std::cout << "CASE " << cs.name
              << " avg_us=" << (totalUs / cs.iters)
              << " min_us=" << minUs
              << " ws=" << workspaceSize
              << " det=" << (deterministic ? "PASS" : "FAIL")
              << std::endl;

    aclrtDestroyEvent(startEv);
    aclrtDestroyEvent(endEv);
    aclDestroyTensor(xTensor);
    aclDestroyTensor(wTensor);
    if (bTensor != nullptr) {
        aclDestroyTensor(bTensor);
    }
    aclDestroyTensor(yTensor);
    if (workspaceDev != nullptr) {
        aclrtFree(workspaceDev);
    }
    aclrtFree(xDev);
    aclrtFree(wDev);
    if (bDev != nullptr) {
        aclrtFree(bDev);
    }
    aclrtFree(yDev);
    return deterministic ? 0 : 2;
}

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <cases.txt>" << std::endl;
        return 1;
    }

    std::ifstream ifs(argv[1]);
    if (!ifs.is_open()) {
        std::cerr << "Cannot open cases file: " << argv[1] << std::endl;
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
        if (!(iss >> cs.name >> cs.dtype >> cs.hasBias
                  >> cs.n >> cs.cIn >> cs.hIn >> cs.wIn
                  >> cs.cOut >> cs.kH >> cs.kW
                  >> cs.stride >> cs.padding >> cs.outputPadding >> cs.dilation
                  >> cs.iters >> cs.xPath >> cs.wPath >> cs.bPath >> cs.yPath)) {
            std::cerr << "Invalid case line: " << line << std::endl;
            return 1;
        }
        cases.push_back(cs);
    }

    CHECK_ACL(aclInit(nullptr));
    int32_t deviceId = 0;
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    int overall = 0;
    for (const auto& cs : cases) {
        int rc = RunOneCase(cs, stream);
        if (rc != 0) {
            overall = rc;
        }
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return overall;
}
