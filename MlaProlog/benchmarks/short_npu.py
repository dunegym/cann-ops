"""Time short MlaProlog calls on Ascend using the supplied example and golden."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


CODE = Path(__file__).resolve().parents[1] / "project/code"


def example(code, rows):
    """Adapt only T-dependent tensors in the supplied seven-token example."""
    if not 1 <= rows <= 16:
        raise ValueError("the sample cache holds 16 tokens")
    cpp = (code / "examples/test_aclnn_mla_prolog.cpp").read_text()
    sample = (code / "samples/sample.py").read_text()

    def adapt(match):
        size = int(match[3])
        if size % 7:
            raise ValueError("unexpected tensor size")
        return f"{match[1]}{rows}{match[2]}{size // 7 * rows},"

    cpp, count = re.subn(r"(Tensor \w+\(\{)7(?![0-9])(.*?\}, ACL_\w+, )(\d+),", adapt, cpp)
    sample, shapes = re.subn(r"\[\s*7(?=,|\])", f"[{rows}", sample)
    if (count, shapes) != (6, 6):
        raise ValueError("unexpected sample tensor layout")
    sample = sample.replace("7168, 0.001", f"{1024 * rows}, 0.001")
    sample = sample.replace("896, 0.001", f"{128 * rows}, 0.001")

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


def run(code, rows):
    cpp, sample = example(code, rows)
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
    parser.add_argument("--rows", nargs="+", type=int, default=[5, 6, 7, 8])
    args = parser.parse_args()
    for t in args.rows:
        print(f"T={t}", flush=True)
        run(args.code.resolve(), t)
