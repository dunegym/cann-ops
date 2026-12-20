"""Check the NPU timing fixture without requiring an Ascend installation."""
import importlib.util
from pathlib import Path
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks/short_npu.py"
spec = importlib.util.spec_from_file_location("short_npu", SCRIPT)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class ShortFixture(unittest.TestCase):
    def test_token_dimensions(self):
        for rows in range(1, 17):
            with self.subTest(rows=rows):
                cpp, sample = bench.example(bench.CODE, rows)
                compile(sample, "case.py", "exec")
                self.assertIn("{7168, 1536}, ACL_BF16, 22020096,", cpp)
                self.assertIn("{7168, 576}, ACL_BF16, 8257536,", cpp)
                self.assertIn(f"{{{rows}, 7168}}, ACL_BF16, {14336 * rows},", cpp)
                self.assertIn(f"{{{rows}}}, ACL_INT64, {8 * rows},", cpp)
                self.assertIn(f"size=[{rows}]", sample)
                self.assertIn(f"[{rows}, 7168]", sample)
                self.assertIn(f"bfloat16), {1024 * rows}, 0.001", sample)
                self.assertIn(f"bfloat16), {128 * rows}, 0.001", sample)
                self.assertEqual(cpp.count("aclrtFree(workspace)"), 1)

    def test_cache_bounds(self):
        for rows in (0, 17):
            with self.assertRaises(ValueError):
                bench.example(bench.CODE, rows)
