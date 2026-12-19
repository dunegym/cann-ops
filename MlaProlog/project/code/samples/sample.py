import argparse
from pathlib import Path

import numpy as np
import reference
from ml_dtypes import bfloat16


ROOT = Path(__file__).resolve().parent

OUTPUTS = [
    ('query.bin', [7, 1, 512], np.dtype(bfloat16), 7168, 0.001, 0.001, 0.001),
    ('query_rope.bin', [
        7,
        1,
        64
    ], np.dtype(bfloat16), 896, 0.001, 0.001, 0.001),
    ('kv_cache_updated.bin', [
        1,
        16,
        1,
        512
    ], np.dtype(bfloat16), 16384, 0.001, 0.001, 0.001),
    ('kr_cache_updated.bin', [
        1,
        16,
        1,
        64
    ], np.dtype(bfloat16), 2048, 0.001, 0.001, 0.001),
]


def generate(directory):
    rng = np.random.default_rng(42)
    for name in ('input', 'output', 'golden'):
        (directory / name).mkdir(parents=True, exist_ok=True)
    for item in OUTPUTS:
        (directory / 'output' / item[0]).unlink(missing_ok=True)
        (directory / 'golden' / item[0]).unlink(missing_ok=True)
    x0 = rng.uniform(-1, 1, [7, 7168]).astype(np.dtype(bfloat16))
    (directory / 'input' / 'token_x.bin').write_bytes(x0.tobytes())
    x1 = rng.uniform(-0.05, 0.05, [7168, 1536]).astype(np.dtype(bfloat16))
    (directory / 'input' / 'weight_dq.bin').write_bytes(x1.tobytes())
    x2 = rng.uniform(-0.05, 0.05, [1536, 128]).astype(np.dtype(bfloat16))
    (directory / 'input' / 'weight_uq_qr.bin').write_bytes(x2.tobytes())
    x3 = rng.uniform(-0.05, 0.05, [1, 64, 512]).astype(np.dtype(bfloat16))
    (directory / 'input' / 'weight_uk.bin').write_bytes(x3.tobytes())
    x4 = rng.uniform(-0.05, 0.05, [7168, 576]).astype(np.dtype(bfloat16))
    (directory / 'input' / 'weight_dkv_kr.bin').write_bytes(x4.tobytes())
    x5 = rng.uniform(0.8, 1.2, [1536]).astype(np.dtype(bfloat16))
    (directory / 'input' / 'rmsnorm_gamma_cq.bin').write_bytes(x5.tobytes())
    x6 = rng.uniform(0.8, 1.2, [512]).astype(np.dtype(bfloat16))
    (directory / 'input' / 'rmsnorm_gamma_ckv.bin').write_bytes(x6.tobytes())
    x7 = rng.uniform(-1, 1, [7, 64]).astype(np.dtype(bfloat16))
    (directory / 'input' / 'rope_sin.bin').write_bytes(x7.tobytes())
    x8 = rng.uniform(-1, 1, [7, 64]).astype(np.dtype(bfloat16))
    (directory / 'input' / 'rope_cos.bin').write_bytes(x8.tobytes())
    x9 = rng.uniform(0, 0, [1, 16, 1, 512]).astype(np.dtype(bfloat16))
    (directory / 'input' / 'kv_cache.bin').write_bytes(x9.tobytes())
    x10 = rng.uniform(0, 0, [1, 16, 1, 64]).astype(np.dtype(bfloat16))
    (directory / 'input' / 'kr_cache.bin').write_bytes(x10.tobytes())
    x11 = rng.integers(0, 15, size=[7], dtype=np.dtype('int64'))
    (directory / 'input' / 'cache_index.bin').write_bytes(x11.tobytes())
    result = reference.impl(x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, **{
        'cache_mode': 'PA_BSND',
        'rmsnorm_epsilon_cq': 1e-05,
        'rmsnorm_epsilon_ckv': 1e-05
    })
    if not isinstance(result, tuple) or len(result) != 4:
        raise ValueError('reference output group count mismatch')
    values = [result[0], result[1], result[2], result[3]]
    for item, array in zip(OUTPUTS, values):
        name, shape, dtype = item[:3]
        if np.isscalar(array):
            array = np.asarray(array).reshape(shape)
        array = np.asarray(array)
        if array.dtype != dtype or list(array.shape) != shape:
            raise ValueError('reference dtype/shape mismatch: ' + name)
        (directory / 'golden' / name).write_bytes(array.tobytes())
    print('Sample data generated.')


def verify(directory):
    passed = True
    expected = {item[0] for item in OUTPUTS}
    for folder in ('output', 'golden'):
        actual = {p.name for p in (directory / folder).iterdir()}
        if actual != expected:
            print('VERIFY ERROR: unexpected or missing files in ' + folder)
            return 1
    for item in OUTPUTS:
        name, shape, dtype, size, rtol, atol, tol = item[:7]
        try:
            raw = (directory / 'output' / name).read_bytes()
            golden = (directory / 'golden' / name).read_bytes()
            if len(raw) != size or len(golden) != size:
                raise ValueError('exact byte size mismatch')
            a, b = [np.frombuffer(v, dtype=dtype) for v in (raw, golden)]
            close = np.isclose(
                a.astype(np.float64),
                b.astype(np.float64),
                rtol=rtol,
                atol=atol,
                equal_nan=True
            )
            bad = int(np.count_nonzero(~close))
            ok = bad <= tol * a.size
            print(
                ('PASS' if ok else 'Wrong Answer')
                + ': ' + name + f', mismatched={bad}/{a.size}'
            )
            passed &= ok
        except (OSError, ValueError) as error:
            print('VERIFY ERROR: ' + name + ': ' + str(error))
            passed = False
    print('PASSED' if passed else 'FAILED')
    return 0 if passed else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('generate', 'verify'))
    parser.add_argument('--directory', type=Path, default=ROOT / 'build-npu')
    args = parser.parse_args()
    try:
        if args.action == 'generate':
            generate(args.directory)
        else:
            raise SystemExit(verify(args.directory))
    except Exception as error:
        print('SAMPLE ERROR: ' + str(error))
        raise SystemExit(2)
