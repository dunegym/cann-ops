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

    def test_reference_shapes(self):
        import ast
        import re
        from math import prod

        ref = (bench.CODE / "samples/reference.py").read_text()
        cases = next(node for node in ast.walk(ast.parse(ref))
                     if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id == "cases")
        self.assertEqual(bench.CASES, tuple(row[:5] for row in ast.literal_eval(cases.value)[:10]))
        for shape in bench.CASES:
            with self.subTest(shape=shape):
                cpp, sample = bench.example(bench.CODE, *shape)
                compile(sample, "case.py", "exec")
                tensors = re.findall(r"\{([\d, ]+)\}, ACL_(BF16|INT64), (\d+),", cpp)
                self.assertEqual(len(tensors), 16)
                for dimensions, dtype, size in tensors:
                    dims = [int(n) for n in dimensions.split(",")]
                    self.assertEqual(int(size), prod(dims) * (2 if dtype == "BF16" else 8))
                t, h, block, blocks, dim = shape
                for dims in ([1536, h * (dim + 64)], [h, dim, 512],
                             [t, h, 512], [t, h, 64], [blocks, block, 1, 512]):
                    self.assertIn(str(dims), sample)
