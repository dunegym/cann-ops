"""Exercise the device scalar RMS helpers on a CPU without the Ascend SDK."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


HEADER = Path(__file__).resolve().parents[1] / "project/code/op_kernel/mla_prolog.h"


@unittest.skipUnless(shutil.which("g++"), "requires g++")
class RmsMath(unittest.TestCase):
    def test_normal_mantissas(self):
        source = HEADER.read_text()
        first = source.index("__aicore__ inline uint32_t BitsOf")
        last = source.index("\n}", source.index("inline float SqrtExact", first)) + 2
        program = """
#include <cassert>
#include <cmath>
#include <cstdint>
#define __aicore__
""" + source[first:last] + """
void check(float x) {
    assert(SqrtExact(x) == std::sqrt(x));
    assert(DivExact(x, 512) == x / 512.0f);
    assert(DivExact(x, 1536) == x / 1536.0f);
}

int main() {
    check(0.0f);
    // All significands for both exponent parities.
    for (uint32_t i = 0; i < (1u << 24); ++i) {
        check(FloatOf((126u << 23) + i));
    }
    // Include the change in the normalization shift for division by 1536.
    for (uint32_t e = 12; e < 255; ++e) {
        for (uint32_t i = 0; i < 3; ++i) {
            check(FloatOf((e << 23) + i));
            check(FloatOf((e << 23) + 0x3fffffu + i));
            check(FloatOf((e << 23) + 0x7fffffu - i));
        }
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "rms"
            subprocess.run(
                ["g++", "-std=c++17", "-O2", "-x", "c++", "-", "-o", str(binary)],
                input=program, text=True, check=True,
            )
            subprocess.run([str(binary)], check=True)
