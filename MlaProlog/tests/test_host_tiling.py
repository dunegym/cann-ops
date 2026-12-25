"""Compile the host scheduling decisions with a small CPU stand-in for CANN."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


CODE = Path(__file__).resolve().parents[1] / "project/code"

PREAMBLE = """
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>

#define OP_CHECK_NULL_WITH_CONTEXT(c, p) assert(p)
#define GET_TPL_TILING_KEY(k) k
#define MLAPROLOG_TPL_SCH_MODE_0 0
#define MLAPROLOG_TPL_SCH_MODE_1 1
namespace ge { constexpr int GRAPH_SUCCESS = 0; }

template<class T> T CeilAlign(T a, T b) { return (a + b - 1) / b * b; }
struct Platform {
    int cores;
    int GetCoreNumAic() const { return cores; }
    int GetLibApiWorkSpaceSize() const { return 16 << 20; }
};
struct Context {
    int blocks = 0;
    int key = -1;
    size_t ws = 0;
    void SetBlockDim(int n) { blocks = n; }
    size_t* GetWorkspaceSizes(int count) { assert(count == 1); return &ws; }
    void SetTilingKey(int k) { key = k; }
};
"""

SIGNATURE = """
int schedule(Context* context, MlaPrologTilingData* tiling, int64_t t, int64_t nHeads,
             int64_t d, int64_t totalCacheRows, Platform ascendcPlatform) {
    const int64_t he = 7168, hcq = 1536, hckv = 512, dr = 64;
    const int64_t aivNum = 2 * ascendcPlatform.cores;
"""

CHECKS = """
void check(int t, int heads, int d, int cache, int cores) {
    Context ctx;
    MlaPrologTilingData m{};
    assert(schedule(&ctx, &m, t, heads, d, cache, Platform{cores}) == 0);
    assert(ctx.blocks == cores && m.usedAic == cores && m.usedAiv == cores * 2);
    assert(ctx.ws > 0);
    const int64_t query = 1024LL * t * heads;
    const int64_t rope = 128LL * t * heads;
    const int64_t ring = m.ringDepth * m.ringStride;
    if (m.cubeFront) {
        assert(ctx.key == 0 && cores >= 17 && t >= 32 && t <= 64 && t % 8 == 0);
        assert(m.ringSplit == 16 && m.ringDepth > 0 && m.sigMode == 7);
        assert(m.strip1 == 16 && m.ringStride == 4 * m.strip1 * t);
        assert(16 * ring <= query && ring <= rope);
        assert(m.wsMat1Off == 0 && m.wsMat2Off == 0);
        return;
    }
    // T <= 16 and D <= 128: the Cube + band kernel; its arena at the start of the workspace allocation when the
    // outputs are too small for it
    assert(ctx.key == (cache > 8192 || (t < 48 && heads > 4)));
    assert(m.fxFront == ((t <= 64 && heads <= 4 && cache <= 8192 && m.fxInWs != 0) ? 1 : 0));
    if (m.fxFront != 0) {
        assert(ctx.ws >= m.arenaBytes);
    }
    if (m.fxFront != 0 && cores * 1 < 24) {
        assert(m.c4Blocks == (t <= 64 && heads <= 4 && m.rowBlocks * m.c1Blocks + m.rowBlocks * 5 > cores &&
                              m.rowBlocks * m.c1Blocks + m.rowBlocks * 4 <= cores) ? 4 : 5);
    }
    if (ctx.key == 1) {
        if (heads <= 2 && cores >= 17 && t >= 32 && t <= 64 && t % 8 == 0)
            assert(false && "missing narrow Cube schedule");
        return;
    }
    assert(m.rowsPerBlock <= 96 && m.rowBlocks <= 43);
    assert(m.rowsPerBlock * (m.rowBlocks - 1) < t && m.rowsPerBlock * m.rowBlocks >= t);
    assert(m.offBm + 1024 * m.rowBlocks <= m.offFlags);
    assert(m.offS2 + 2LL * t * std::max(576, heads * (d + 64)) <= m.offS1);
    assert(m.offRing + m.ringSplit * ring <= m.arenaBytes);
    if (m.offS4 != m.offS2) {
        // the shapes with the arena at the allocation start keep S4 apart from S2 as well
        assert((!m.fxInWs || m.fxFront != 0) && m.offS4 >= m.offRing + m.ringSplit * ring);
        assert(m.offS4 + 2LL * t * 576 <= m.arenaBytes);
    }
    if (m.fxInWs) {
        assert(m.ringSplit == cores && ctx.ws >= m.arenaBytes);
    } else {
        assert(m.arenaBytes <= query && (cores - m.ringSplit) * ring <= rope);
    }
}

int main() {
    for (int t = 1; t <= 4096; ++t)
        for (int h = 1; h <= 128; h *= 2)
            for (int d : {64, 128, 256})
                for (int cache : {8192, 8208})
                    for (int cores : {20, 24})
                        check(t, h, d, cache, cores);
    for (int t = 1; t <= 64; ++t)
        for (int cores : {16, 17})
            check(t, 1, 128, 8192, cores);
}
"""


@unittest.skipUnless(shutil.which("g++"), "requires g++")
class HostTiling(unittest.TestCase):
    def test_dispatch_and_buffer_bounds(self):
        data = (CODE / "op_kernel/mla_prolog_tiling_data.h").read_text()
        host = (CODE / "op_host/mla_prolog_tiling.cpp").read_text()
        start = data.index("struct MlaPrologTilingData")
        layout = data[start:data.index("};", start) + 2]
        begin = host.index("    const int64_t aicNum =")
        decisions = host[begin:host.index("static ge::graphStatus TilingParse", begin)]
        program = PREAMBLE + layout + SIGNATURE + decisions + CHECKS
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "tiling"
            subprocess.run(
                ["g++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", binary],
                input=program, text=True, check=True,
            )
            subprocess.run([binary], check=True)

    def test_kv_column_ownership(self):
        """Compile the kernel partitioner and production normalization loop bounds."""
        kernel = (CODE / "op_kernel/mla_prolog.h").read_text()
        start = kernel.index("inline void Mat4Block(")
        partition = kernel[start:kernel.index("\n    }", start) + 6].replace(") const", ")")
        norm = kernel.index("inline void Norm2Block(")
        start = kernel.index("for (int32_t c = bs;", norm)
        loop = kernel[start:kernel.index("{", start)]
        program = PREAMBLE + """
        constexpr int64_t hckv_ = 512, dr_ = 64;
        int32_t c4Blocks_;
        """ + partition + """
        int main() {
            for (int count : {1, 2, 4, 5}) {
                c4Blocks_ = count;
                int owners[4] = {};
                for (int cb = 0; cb < count; ++cb) {
                    int32_t bs, be;
                    Mat4Block(cb, bs, be);
                    """ + loop + """ {
                        assert(c >= 0 && c % 128 == 0 && c + 128 <= hckv_);
                        assert(c >= bs && c + 128 <= be);
                        ++owners[c / 128];
                    }
                }
                for (int n : owners) assert(n == 1);
            }
        }
        """
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "kv_ownership"
            subprocess.run(
                ["g++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", binary],
                input=program, text=True, check=True,
            )
            subprocess.run([binary], check=True)

    def test_rope_batch_token_boundaries(self):
        kernel = (CODE / "op_kernel/mla_prolog.h").read_text()
        start = kernel.index("const int64_t per =", kernel.index("inline void StageMat23Aiv"))
        stop = kernel.index("\n            } else {", start)
        program = PREAMBLE + """
        #include <vector>
        int main() {
          for (int nHeads_ = 1; nHeads_ < 128; ++nHeads_)
          for (int t_ : {1, 7, 32, 49, 128, 257})
          for (int aivNum_ : {32, 40, 48}) {
            std::vector<int> seen(t_ * nHeads_);
            int s2Gm_ = 0, queryRopeGm_ = 0, cols = 320, d_ = 256, dr_ = 64;
            for (int aivIdx_ = 0; aivIdx_ < aivNum_; ++aivIdx_) {
              bool initialCall = true;
              auto RopeRows = [&](int, int64_t src, int, int64_t row, int, int heads,
                                  int count, int, int64_t dst, int, bool init) {
                assert(init == initialCall && count >= 1 && count <= 32);
                initialCall = false;
                assert(src == dst / dr_ * cols + d_);
                for (int k = 0; k < count; ++k) {
                  int i = dst / dr_ + k;
                  assert(i / heads == row + k / heads);
                  ++seen.at(i);
                }
              };
        """ + kernel[start:stop] + """
            }
            for (int n : seen) assert(n == 1);
          }
        }
        """
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "rope_batches"
            subprocess.run(
                ["g++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", binary],
                input=program, text=True, check=True,
            )
            subprocess.run([binary], check=True)
