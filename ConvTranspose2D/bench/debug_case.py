#!/usr/bin/env python3
"""Run one shape on the NPU binary and show where the output is wrong.

Usage:
    debug_case.py <path_to_test_npu> dtype has_bias n c_in h_in w_in c_out k_h k_w \
                  stride padding output_padding dilation [seed]

dtype is fp16 or fp32. Prints the bad-element count, an error map of the first (n, co) slice
('#' correct value, '.' correct zero, 'X' wrong), errors per row and column phase, and the first
wrong elements.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def conv_transpose2d_ref(x, w, b, stride, padding, out_pad, dilation):
    """fp32 reference in the gather form.

    y[n, co, oh, ow] = b[co] + sum_{ci, kh, kw} x[n, ci, ih, iw] * w[ci, co, kh, kw] over the
    positions with ih = (oh + padding - kh * dilation) / stride and iw likewise integral and in range.
    """
    n, c_in, h_in, w_in = x.shape
    _, c_out, k_h, k_w = w.shape
    h_out = (h_in - 1) * stride - 2 * padding + dilation * (k_h - 1) + out_pad + 1
    w_out = (w_in - 1) * stride - 2 * padding + dilation * (k_w - 1) + out_pad + 1
    y = np.zeros((n, c_out, h_out, w_out), dtype=np.float32)
    oh = np.arange(h_out)
    ow = np.arange(w_out)
    for kh in range(k_h):
        ih = oh + padding - kh * dilation
        rows_ok = (ih % stride == 0) & (ih >= 0) & (ih < h_in * stride)
        xr = x[:, :, np.where(rows_ok, ih // stride, 0), :]
        if not rows_ok.all():
            xr = xr * rows_ok[None, None, :, None]
        for kw in range(k_w):
            iw = ow + padding - kw * dilation
            cols_ok = (iw % stride == 0) & (iw >= 0) & (iw < w_in * stride)
            xw = xr[..., np.where(cols_ok, iw // stride, 0)]
            if not cols_ok.all():
                xw = xw * cols_ok[None, None, None, :]
            y += np.einsum("nchw,ck->nkhw", xw, w[:, :, kh, kw], optimize=True)
    if b is not None:
        y += b[None, :, None, None]
    return y


def main(argv):
    if len(argv) < 15:
        print(__doc__, file=sys.stderr)
        return 2
    runner = argv[1]
    dtype = argv[2]
    has_bias = int(argv[3])
    n, c_in, h_in, w_in, c_out, k_h, k_w, stride, padding, out_pad, dilation = (int(v) for v in argv[4:15])
    seed = int(argv[15]) if len(argv) > 15 else 7

    np_dt = np.float16 if dtype == "fp16" else np.float32
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n, c_in, h_in, w_in)).astype(np_dt)
    w = rng.normal(0.0, 0.2, size=(c_in, c_out, k_h, k_w)).astype(np_dt)
    b = rng.normal(0.0, 0.5, size=(c_out,)).astype(np.float32) if has_bias else None
    ref = conv_transpose2d_ref(
        x.astype(np.float32), w.astype(np.float32), b, stride, padding, out_pad, dilation)
    tol = 1e-3 if dtype == "fp16" else 1e-4

    with tempfile.TemporaryDirectory(prefix="ct2d_dbg_") as tmp:
        tmp = Path(tmp)
        x_p, w_p, b_p, y_p = (tmp / f"{name}.bin" for name in ("x", "w", "b", "y"))
        x.tofile(x_p)
        w.tofile(w_p)
        if has_bias:
            b.tofile(b_p)
        cases = tmp / "cases.txt"
        cases.write_text(
            f"dbg {dtype} {has_bias} {n} {c_in} {h_in} {w_in} {c_out} {k_h} {k_w} "
            f"{stride} {padding} {out_pad} {dilation} 1 {x_p} {w_p} {b_p if has_bias else 'none'} {y_p}\n",
            encoding="utf-8")
        proc = subprocess.run([runner, str(cases)], capture_output=True, text=True)
        for line in proc.stdout.splitlines():
            if line.startswith("CASE "):
                print(line)
        if proc.stderr.strip():
            print("stderr:", proc.stderr.strip()[-500:], file=sys.stderr)
        if not y_p.is_file():
            print("no output written (runner error)")
            return 1
        out = np.fromfile(y_p, dtype=np_dt).reshape(ref.shape)

    h_out, w_out = ref.shape[2], ref.shape[3]
    got = out.astype(np.float32)
    want = ref.astype(np.float32)
    bad = (np.abs(got - want) > tol) & (np.abs(got - want) > tol * np.abs(want))
    bad |= ~np.isfinite(got)
    print(f"shape n={n} ci={c_in} h={h_in} w={w_in} co={c_out} k={k_h}x{k_w} s={stride} p={padding} "
          f"op={out_pad} dil={dilation} dtype={dtype} bias={has_bias} -> hOut={h_out} wOut={w_out}")
    print(f"bad elements: {int(bad.sum())} of {bad.size}   max_abs_err={float(np.abs(got - want).max()):.3g}")
    if stride > 1:
        print("bad per row phase (oh % s):", [int(bad[:, :, r::stride, :].sum()) for r in range(stride)])
        print("bad per col phase (ow % s):", [int(bad[:, :, :, r::stride].sum()) for r in range(stride)])
    print("bad per co:", [int(bad[:, c].sum()) for c in range(c_out)], " per n:", [int(bad[i].sum()) for i in range(n)])

    # Error map of the first (n, co) slice: '#' correct non-zero, '.' correct zero, 'X' wrong.
    max_rows, max_cols = 36, 64
    row_step = max(1, -(-h_out // max_rows))
    col_step = max(1, -(-w_out // max_cols))
    print(f"map of (n=0, co=0), rows every {row_step}, cols every {col_step}:")
    for oh in range(0, h_out, row_step):
        line = []
        for ow in range(0, w_out, col_step):
            if bad[0, 0, oh, ow]:
                line.append("X")
            elif abs(want[0, 0, oh, ow]) > 1e-6:
                line.append("#")
            else:
                line.append(".")
        print(f"  oh={oh:3d} {''.join(line)}")

    idx = np.argwhere(bad)[:10]
    for i in idx:
        i = tuple(int(v) for v in i)
        print(f"  wrong at n={i[0]} co={i[1]} oh={i[2]} ow={i[3]}: got={got[i]:.5g} want={want[i]:.5g}")
    return 1 if bad.any() else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
