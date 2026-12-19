#!/usr/bin/env python3
"""Generate PyTorch golden references, run NPU test_npu binary, and verify accuracy & timing."""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CASES = [
    # (name, dtype, has_bias, N, C_in, H_in, W_in, C_out, kH, kW, stride, padding, output_padding, dilation, iters)
    # Small cases -> AIV-only path
    ("ex1_small_fp32", "fp32", 1, 1, 4, 8, 8, 4, 3, 3, 1, 0, 0, 1, 20),
    ("ex1_small_fp16_nobias", "fp16", 0, 1, 4, 8, 8, 4, 3, 3, 1, 0, 0, 1, 20),
    ("edge_1x1x1x1_fp32", "fp32", 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 10),
    ("edge_1x1x1x1_fp16_nobias", "fp16", 0, 1, 1, 1, 1, 1, 1, 1, 2, 0, 1, 1, 10),
    ("edge_large_pad_outpad_fp32", "fp32", 1, 1, 4, 5, 6, 3, 3, 3, 4, 3, 3, 1, 10),
    ("wide_w2051_s3_fp16", "fp16", 1, 1, 2, 2, 700, 2, 3, 3, 3, 1, 2, 1, 10),
    # Medium / Large cases -> Cube + Vector fused path
    ("ex2_med_fp32", "fp32", 1, 2, 32, 32, 32, 32, 3, 3, 2, 1, 1, 1, 10),
    ("ex2_med_fp16", "fp16", 1, 2, 32, 32, 32, 32, 3, 3, 2, 1, 1, 1, 10),
    ("ex3_real_fp32", "fp32", 1, 1, 64, 64, 64, 32, 5, 5, 2, 2, 1, 1, 5),
    ("ex3_real_fp16", "fp16", 1, 1, 64, 64, 64, 32, 5, 5, 2, 2, 1, 1, 5),
    ("cube_asym_dil_fp32", "fp32", 1, 3, 5, 7, 11, 9, 3, 5, 3, 2, 2, 2, 10),
    ("cube_asym_dil_fp16", "fp16", 1, 3, 5, 7, 11, 9, 5, 3, 2, 1, 0, 3, 10),
    ("cube_unaligned_fp32", "fp32", 0, 2, 13, 17, 19, 17, 4, 4, 3, 1, 2, 1, 10),
    ("cube_unaligned_fp16", "fp16", 1, 2, 13, 17, 19, 17, 4, 4, 3, 1, 2, 1, 10),
    ("cube_wide_w512_fp16", "fp16", 1, 1, 8, 8, 512, 8, 3, 3, 2, 1, 1, 1, 10),
    ("cube_large_k15_fp32", "fp32", 1, 1, 4, 8, 8, 4, 15, 15, 2, 7, 1, 1, 10),
    ("cube_cin512_fp16", "fp16", 1, 1, 512, 8, 8, 32, 3, 3, 2, 1, 1, 1, 5),
    ("cube_cin512_fp32", "fp32", 1, 1, 512, 8, 8, 32, 3, 3, 2, 1, 1, 1, 5),
    ("cube_case13_like_fp16", "fp16", 1, 2, 64, 64, 64, 64, 3, 3, 2, 1, 1, 1, 3),
    ("cube_case13_like_fp32", "fp32", 1, 2, 64, 64, 64, 64, 3, 3, 2, 1, 1, 1, 3),
    ("s1_fp16_w20_k5", "fp16", 1, 1, 16, 16, 16, 16, 5, 5, 1, 0, 0, 1, 10),
    ("s1_fp16_w32_k5", "fp16", 1, 2, 16, 28, 28, 16, 5, 5, 1, 0, 0, 1, 10),
]


def run_suite(runner_bin: str) -> int:
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory(prefix="ct2d_npu_") as tmpdir:
        tmp = Path(tmpdir)
        case_lines = []
        goldens = {}
        for idx, spec in enumerate(CASES):
            (name, dtype, has_bias, n, c_in, h_in, w_in, c_out, k_h, k_w,
             stride, padding, out_pad, dilation, iters) = spec
            np_dt = np.float16 if dtype == "fp16" else np.float32
            torch_dt = torch.float16 if dtype == "fp16" else torch.float32

            x_np = rng.normal(0.0, 1.0, size=(n, c_in, h_in, w_in)).astype(np_dt)
            w_np = rng.normal(0.0, 0.2, size=(c_in, c_out, k_h, k_w)).astype(np_dt)
            b_np = rng.normal(0.0, 0.5, size=(c_out,)).astype(np.float32) if has_bias else None

            x_t = torch.from_numpy(x_np).float()
            w_t = torch.from_numpy(w_np).float()
            b_t = torch.from_numpy(b_np).float() if has_bias else None
            y_ref = F.conv_transpose2d(
                x_t, w_t, b_t,
                stride=stride, padding=padding, output_padding=out_pad, dilation=dilation,
            ).to(torch_dt).numpy()

            x_path = tmp / f"{idx}_x.bin"
            w_path = tmp / f"{idx}_w.bin"
            b_path = tmp / f"{idx}_b.bin"
            y_path = tmp / f"{idx}_y.bin"
            x_np.tofile(x_path)
            w_np.tofile(w_path)
            if has_bias:
                b_np.tofile(b_path)
            goldens[name] = (y_ref, dtype)

            case_lines.append(
                f"{name} {dtype} {has_bias} {n} {c_in} {h_in} {w_in} "
                f"{c_out} {k_h} {k_w} {stride} {padding} {out_pad} {dilation} "
                f"{iters} {x_path} {w_path} {b_path if has_bias else 'none'} {y_path}"
            )

        cases_txt = tmp / "cases.txt"
        cases_txt.write_text("\n".join(case_lines) + "\n", encoding="utf-8")

        proc = subprocess.run([runner_bin, str(cases_txt)], capture_output=True, text=True)
        print(proc.stdout, end="")
        if proc.stderr:
            print(proc.stderr, file=sys.stderr, end="")
        if proc.returncode != 0:
            print(f"Runner exited with code {proc.returncode}", file=sys.stderr)
            return proc.returncode

        timings = {}
        for line in proc.stdout.splitlines():
            if line.startswith("CASE "):
                parts = dict(kv.split("=", 1) for kv in line.split()[2:] if "=" in kv)
                name = line.split()[1]
                timings[name] = parts

        all_pass = True
        print("\n=== ACCURACY & PERFORMANCE SUMMARY ===")
        for idx, spec in enumerate(CASES):
            name = spec[0]
            y_ref, dtype = goldens[name]
            np_dt = np.float16 if dtype == "fp16" else np.float32
            tol = 1e-3 if dtype == "fp16" else 1e-4

            y_path = tmp / f"{idx}_y.bin"
            y_npu = np.fromfile(y_path, dtype=np_dt).reshape(y_ref.shape)

            diff = np.abs(y_npu.astype(np.float32) - y_ref.astype(np.float32))
            ref_abs = np.abs(y_ref.astype(np.float32))
            max_abs = float(np.max(diff))
            rel = diff / np.maximum(ref_abs, 1e-8)
            max_rel = float(np.max(rel))
            bad_mask = (diff > tol) & (diff > tol * ref_abs)
            err_pct = 100.0 * float(np.mean(bad_mask))
            has_nan_inf = bool(np.any(~np.isfinite(y_npu)))
            ok = (not has_nan_inf) and (err_pct == 0.0)
            if not ok:
                all_pass = False
            t = timings.get(name, {})
            print(
                f"{'PASS' if ok else 'FAIL'} {name:28s} "
                f"max_abs={max_abs:.2e} max_rel={max_rel:.2e} err%={err_pct:.4f}% "
                f"ws={t.get('ws', '?')} avg_us={t.get('avg_us', '?')} min_us={t.get('min_us', '?')} det={t.get('det', '?')}"
            )

        return 0 if all_pass else 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <path_to_test_npu>", file=sys.stderr)
        sys.exit(1)
    sys.exit(run_suite(sys.argv[1]))
