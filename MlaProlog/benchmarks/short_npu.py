"""Time MlaProlog calls on Ascend using the supplied example and golden."""

import argparse
import hashlib
from math import prod
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


CODE = Path(__file__).resolve().parents[1] / "project/code"


# T, N, block size, block count, D from samples/reference.py.
CASES = (
    (7, 1, 16, 1, 64), (7, 1, 16, 1, 128), (8, 1, 16, 1, 256),
    (16, 2, 32, 1, 64), (48, 2, 16, 3, 128), (64, 4, 64, 1, 256),
    (128, 8, 128, 1, 64), (192, 8, 64, 3, 128), (256, 16, 128, 2, 256),
    (480, 16, 96, 5, 64),
)


def example(code, rows, heads=1, block=16, blocks=1, dim=64):
    """Use one shape table for the ACL tensors and NumPy fixtures."""
    capacity = block * blocks
    if not 1 <= rows <= capacity:
        raise ValueError("token count exceeds the sample cache")
    cpp = (code / "examples/test_aclnn_mla_prolog.cpp").read_text()
    sample = (code / "samples/sample.py").read_text()
    inputs = [[rows, 7168], [7168, 1536], [1536, heads * (dim + 64)],
              [heads, dim, 512], [7168, 576], [1536], [512], [rows, 64],
              [rows, 64], [blocks, block, 1, 512], [blocks, block, 1, 64], [rows]]
    outputs = [[rows, heads, 512], [rows, heads, 64], inputs[9], inputs[10]]

    def adapt(match):
        shape = (inputs if match[2] == "input" else outputs)[int(match[3])]
        size = prod(shape) * (8 if match[4] == "ACL_INT64" else 2)
        return f"{match[1]}{{{str(shape)[1:-1]}}}, {match[4]}, {size},"

    cpp, count = re.subn(
        r"(Tensor (input|output)_(\d+)_0\(\s*)\{[^}]+\},\s*(ACL_BF16|ACL_INT64),\s*\d+,",
        adapt, cpp)
    if count != len(inputs) + len(outputs):
        raise ValueError("unexpected ACL tensor layout")
    for i, shape in enumerate(inputs):
        sample, count = re.subn(rf"(    x{i} = rng\.[^\n]*?)\[[\d, ]+\]",
                                lambda m: m[1] + str(shape), sample)
        if count != 1:
            raise ValueError(f"unexpected sample input {i}")
    # Preserve the original seven-token RNG range for comparable hashes.
    sample = sample.replace("rng.integers(0, 15,", f"rng.integers(0, {capacity - 1},")
    out_shapes = iter(outputs)

    def metadata(match):
        shape = next(out_shapes)
        return f"{match[1]}{shape}, np.dtype(bfloat16), {2 * prod(shape)},"

    sample, count = re.subn(r"(\('.*?\.bin', )\[[\d,\s]+\], np.dtype\(bfloat16\), \d+,",
                            metadata, sample)
    if count != len(outputs):
        raise ValueError("unexpected sample output layout")

    # Recreate the executor on every call. Keep allocation and verification
    # outside the measured interval and reuse only the stream and events.
    start = cpp.index("            uint64_t size = 0;")
    launch = cpp.index("            check(aclnnMlaProlog(workspace", start)
    sync = cpp.index("            check(aclrtSynchronizeStream", launch)
    save = cpp.index("            output_0_0.save", sync)
    free = cpp.index("            if (workspace)", save)
    end = cpp.index("        }", free)
    timed = cpp[:start] + """
            aclrtEvent a, b;
            check(aclrtCreateEvent(&a));
            check(aclrtCreateEvent(&b));
            std::vector<float> us;
            for (int i = 0; i < 55; ++i) {
""" + cpp[start:launch] + """
            check(aclrtRecordEvent(a, stream));
""" + cpp[launch:sync] + """
            check(aclrtRecordEvent(b, stream));
""" + cpp[sync:save] + """
            float ms = 0;
            check(aclrtEventElapsedTime(&ms, a, b));
            if (i >= 5) us.push_back(ms * 1000);
""" + cpp[free:end] + """
            }
            check(aclrtDestroyEvent(a));
            check(aclrtDestroyEvent(b));
            std::sort(us.begin(), us.end());
            std::cout << "us p10 median p90 " << us[5] << " "
                      << (us[24] + us[25]) / 2 << " " << us[44] << std::endl;
""" + cpp[save:free] + cpp[end:]
    return timed, sample


def run(code, *shape):
    cpp, sample = example(code, *shape)
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    vendor = code / "build/packages/vendors/mla_prolog_custom"
    lib = vendor / "op_api/lib"
    if not (lib / "libcust_opapi.so").is_file():
        raise FileNotFoundError(f"Build {code} with bash build.sh first")
    env = dict(os.environ, ASCEND_CUSTOM_OPP_PATH=str(vendor), OPENBLAS_NUM_THREADS="1")
    env["LD_LIBRARY_PATH"] = f"{lib}:{cann}/lib64:" + env.get("LD_LIBRARY_PATH", "")
    env["PYTHONPATH"] = str(code / "samples") + os.pathsep + env.get("PYTHONPATH", "")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "bench.cpp").write_text(cpp)
        (root / "case.py").write_text(sample)

        def invoke(*args):
            subprocess.run(args, env=env, cwd=root, check=True)

        invoke("g++", "-O2", "-std=c++17", "bench.cpp", "-o", "bench",
               f"-I{code}/examples", f"-I{vendor}/op_api/include", f"-I{cann}/include",
               f"-L{lib}", f"-L{cann}/lib64", "-lcust_opapi", "-lascendcl", "-lnnopbase")
        invoke(sys.executable, "case.py", "generate", "--directory", "data")
        invoke("./bench", "data", env.get("DEVICE_ID", "0"))
        invoke(sys.executable, "case.py", "verify", "--directory", "data")
        for path in sorted((root / "data/output").glob("*.bin")):
            print(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, default=CODE)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rows", nargs="+", type=int, choices=range(1, 17))
    group.add_argument("--cases", nargs="+", type=int, choices=range(1, len(CASES) + 1))
    args = parser.parse_args()
    shapes = ([CASES[i - 1] for i in args.cases] if args.cases else
              [(t, 1, 16, 1, 64) for t in (args.rows or [5, 6, 7, 8])])
    for shape in shapes:
        print("T N BS BN D", *shape, flush=True)
        run(args.code.resolve(), *shape)
