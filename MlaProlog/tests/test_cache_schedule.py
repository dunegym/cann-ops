"""CPU model of MlaProlog cache partitioning, independent of the CANN SDK."""
import random
import unittest


def blocks(t, limit=96):
    count = (t + limit - 1) // limit
    rows = ((t + count - 1) // count + 7) // 8 * 8
    return [range(i, min(t, i + rows)) for i in range(0, count * rows, rows)]


class CacheSchedule(unittest.TestCase):
    def test_owned_rms_dma_and_batches(self):
        for count in range(1, 97):
            half = (count + 1) // 2
            for chunks in (4, 16):
                origin = 96
                pitch = (origin + count + 7) // 8 * 8
                seen = []
                for begin, end in ((0, half), (half, count)):
                    if begin == end:
                        continue
                    rows = end - begin
                    stride = (rows + 7) // 8 * 8
                    self.assertLessEqual(stride * chunks * 4, 6 * 1024)
                    gap = (pitch - rows) * 4
                    src = (origin + begin) * 4
                    for chunk in range(chunks):
                        self.assertEqual(src // 4, chunk * pitch + origin + begin)
                        self.assertLessEqual(src // 4 + rows, (chunk + 1) * pitch)
                        src += rows * 4 + gap
                    # BatchRms moves each slice to the front of the same UB vector.
                    rms = list(range(begin, end))
                    for r in range(begin, end, 8):
                        n = min(8, end - r)
                        rms[:n] = rms[r - begin:r - begin + n]
                        seen.extend(rms[:n])
                self.assertEqual(seen, list(range(count)))

    def test_rms_vector_pairing(self):
        for rows in range(1, 49):
            m8 = (rows + 7) // 8 * 8
            for chunks in (4, 16):
                # Keep the expression tree so reassociation is observable.
                partial = [[(c, r) for r in range(rows)] for c in range(chunks)]
                expected = partial.copy()
                step = 1
                while step < chunks:
                    self.assertLessEqual(step * 2 * m8 // 8, 255)
                    expected = [list(zip(a, b)) for a, b in zip(expected[::2], expected[1::2])]
                    for c in range(0, chunks, 2 * step):
                        partial[c] = list(zip(partial[c], partial[c + step]))
                    step *= 2
                self.assertEqual(partial[0], expected[0])

    def test_short_projection_dma(self):
        for rows in range(5, 9):
            depth = 128
            pad = 8
            # Accumulator, expanded X, BF16 result, two BF16 DMA slots
            # per input and a single converted FP32 tile per input.
            end = pad * 64 * 6 + depth * rows * 32 + depth * (64 + pad) * 8
            self.assertLessEqual(end, 112 * 1024)
            self.assertLessEqual(128 * 1024 + pad * 64 * 4, 146 * 1024)
            self.assertEqual(1024 % depth, 0)
            self.assertEqual(7168 // depth, 56)
            for part in range(7):
                self.assertEqual((part * 1024 // depth) % 2, 0)

    def test_kv_task_rotation(self):
        for cores in (16, 17, 20, 24, 32):
            for q in range(1, 2 * cores + 1):
                starts = [c if q >= cores else (c - q) % cores for c in range(cores)]
                self.assertEqual(sorted(starts), list(range(cores)))
                for tasks in (1, 5, cores - 1, cores, cores + 1, 3 * cores):
                    seen = [i for start in starts for i in range(start, tasks, cores)]
                    self.assertEqual(sorted(seen), list(range(tasks)))
                    if q < cores:
                        self.assertEqual(starts[q:], list(range(cores - q)))

    def test_direct_s2_strided_tiles(self):
        for heads in (1, 2, 4, 8, 16, 32, 64):
            for dim in (64, 128, 256):
                cols = dim + 64
                pitch = heads * cols
                for row in (0, 63, 95, 4095):
                    cursor = row * pitch
                    for h in range(heads):
                        for c in range(0, cols, 128):
                            offset = row * pitch + h * cols + c
                            self.assertEqual(offset, cursor)
                            cursor += min(128, cols - c)
                    self.assertEqual(cursor, (row + 1) * pitch)
                    self.assertLessEqual(cursor, (row + 1) * heads * 512)

    def test_cube_front_rings(self):
        for t in range(8, 65, 8):
            for heads in (1, 2, 4):
                stride = t * 16 * 4
                self.assertLessEqual(16 * heads * stride, t * heads * 512 * 2)
                self.assertLessEqual(heads * stride, t * heads * 64 * 2)
                owners = []
                for core in range(17):
                    tiles = range(2 * core, min(2 * core + 2, 33))
                    for i, group in enumerate(tiles):
                        self.assertEqual(2 * core + i, group)
                        owners.append(group)
                    strips = len(tiles) * 4
                    self.assertEqual(len(range(heads, strips)), max(0, strips - heads))
                self.assertEqual(owners, list(range(33)))
                self.assertLessEqual(146 * 1024 + t * 128, 162 * 1024)

    def test_local_s2_rows(self):
        for cores in (24, 32, 40, 48, 64):
            for heads in (1, 2):
                for d in (64, 128, 256):
                    groups = heads * (d + 64) // 64
                    workers = cores // (2 * groups)
                    for t in range(1, min(64, 16 * workers) + 1):
                        batch = t * heads // 3
                        if batch == 0:
                            continue
                        height = (t + workers - 1) // workers
                        self.assertLessEqual(104 * 1024 + height * 1536, 128 * 1024)
                        capacity = heads * 4
                        for begin in range(0, groups, capacity):
                            width = min(groups - begin, capacity)
                            self.assertLessEqual(4 * 64 * t * width, 2 * heads * 512 * t)
                        copied = []
                        for row in range(0, t, height):
                            for start in range(0, t, batch):
                                lo = max(row, start)
                                hi = min(row + height, start + batch, t)
                                copied.extend(range(lo, hi))
                        self.assertEqual(copied, list(range(t)))

    def test_split_projection(self):
        for cores in (24, 32, 40, 48, 64):
            for groups in (2, 3, 4, 5, 6, 8, 9, 10, 12):
                workers = cores // (groups * 2)
                team = groups * workers
                for rows in range(1, 65):
                    height = (rows + 8 * workers - 1) // (8 * workers) * 8
                    counts = [[0] * (groups * rows) for _ in range(2)]
                    for core in range(cores):
                        upper = int(core >= team)
                        stripe, col = divmod(core - upper * team, groups)
                        for r in range(stripe * height, min((stripe + 1) * height, rows)):
                            counts[upper][col * rows + r] += 1
                    self.assertEqual(counts, [[1] * (groups * rows)] * 2)
                    self.assertLessEqual(groups * rows * 64 * 4, rows * 1536 * 2)

    def test_repeated_panel_layout(self):
        for rows in range(1, 5):
            for r in range(rows):
                for k in range(16):
                    for panel in range(7):
                        self.assertEqual(r * 64 + panel * 8 * rows * 8, (panel * rows + r) * 64)
                        self.assertEqual(k * 64 + panel * 128 * 8, (panel * 16 + k) * 64)
                        self.assertEqual(k * rows + r + panel * 16 * rows, (panel * 16 + k) * rows + r)
        self.assertEqual([j * 1024 + c * 16 + k for j in range(7) for c in range(64) for k in range(16)],
                         list(range(7168)))

    def test_short_cache_last_writer(self):
        rng = random.Random(67)
        for t in range(1, 65):
            for slots in ([1] * t, list(range(t)), [i % 4 for i in range(t)],
                          [rng.randrange(32) for _ in range(t)]):
                expected = {slot: i for i, slot in enumerate(slots)}
                for cores in (2, 24, 40, 48):
                    writes = [(slots[r], r) for core in range(cores)
                              for r in range(core, t, cores) if slots[r] not in slots[r + 1:]]
                    self.assertEqual(len(writes), len(expected))
                    self.assertEqual(dict(writes), expected)

    def test_packed_offsets(self):
        for lanes in (16, 32, 64, 128, 192, 256):
            steps = 32 if lanes <= 32 else (16 if lanes == 64 else (8 if lanes == 128 else 4))
            self.assertLessEqual(lanes * steps * 4, 4096)
            for stride in (4, 256, 384, 512):
                offsets = [i * 4 for i in range(lanes)]
                j = 1
                while j < steps:
                    offsets += [x + j * stride for x in offsets]
                    j *= 2
                self.assertEqual(offsets, [s * stride + i * 4 for s in range(steps) for i in range(lanes)])

    def test_kv_tail_schedule(self):
        for cores in (16, 20, 24, 32):
            for blocks in range(1, cores // 5 + 1):
                tiles = [[] for _ in range(blocks)]
                for core in range(cores):
                    for task in range(core, blocks * 5, cores):
                        row, col = divmod(task, 5)
                        tiles[row].extend(range(col * 128, min((col + 1) * 128, 576)))
                for row in tiles:
                    self.assertEqual(sorted(row), list(range(576)))

    def test_strided_broadcast(self):
        for rows in range(1, 17):
            depth = 64
            pad = (rows + 7) // 8 * 8
            size = pad * 64 * 6 + depth * rows * 32 + 12 * depth * (64 + pad) + 4 * pad * depth
            self.assertLessEqual(size, 104 * 1024)
            blocks = [None] * (rows * depth)
            for r in range(rows):
                for repeat in range(depth // 8):
                    for lane in range(8):
                        block = r + repeat * (8 * rows) + lane * rows
                        blocks[block] = (r, repeat * 8 + lane)
            self.assertEqual(blocks, [(r, k) for k in range(depth) for r in range(rows)])

    def test_vector_chunk_depth(self):
        for rows in range(1, 65):
            pad = (rows + 7) // 8 * 8
            depth = 64 if rows <= 32 else 32
            for panel in (64, 128, 256, 768, 1024):
                self.assertEqual(panel % depth, 0)
            # Accumulator, broadcast, result, double-buffered weights and
            # activations (BF16 and FP32), followed by transposed activations.
            size = pad * 64 * (4 + 4 + 2) + 12 * depth * (64 + pad) + 4 * pad * depth
            self.assertLessEqual(size, 104 * 1024)
            self.assertLessEqual(pad * depth * 4, 8 * 1024)
            self.assertLessEqual(128 * 1024 + pad * 64 * 4, 146 * 1024)

    def test_ub_capacity(self):
        for t in range(48, 97):
            short = blocks(t, 32)
            self.assertTrue(all(0 < len(g) <= 32 for g in short))
            self.assertEqual(sum(map(len, short)), t)
        for t in range(48, 4097):
            groups = blocks(t)
            self.assertLessEqual(len(groups) * 1024, (88 - 40) * 1024)
            self.assertTrue(all(0 < len(g) <= 96 and g.start % 8 == 0 for g in groups))
            self.assertEqual(sum(map(len, groups)), t)

    def test_last_writer(self):
        rng = random.Random(42)
        for t in (96, 97, 191, 192, 961, 1024, 1025, 1057, 2048, 4095, 4096):
            for slots in ([8191] * t, list(range(t)), [rng.randrange(257) for _ in range(t)]):
                groups = blocks(t)
                bitmaps = [set(slots[i] for i in g) for g in groups]
                writes = {}
                for b, group in enumerate(groups):
                    seen = set().union(*bitmaps[b + 1:])
                    local = slots[group.start:group.stop]
                    for r in reversed(range(len(local))):
                        slot = local[r]
                        if slot not in seen:
                            self.assertNotIn(slot, writes)
                            writes[slot] = group.start + r
                            seen.add(slot)
                self.assertEqual(writes, {s: i for i, s in enumerate(slots)})

    def test_vector_panel_alignment(self):
        for k in (64, 128, 256, 1536, 7168):
            remaining = k
            while remaining:
                panel = 1024 if remaining >= 2048 else remaining
                if 1024 < remaining < 2048:
                    panel = (remaining // 2 + 15) // 16 * 16
                self.assertEqual(panel % 32, 0)
                remaining -= panel

    def test_vector_layout(self):
        for rows in range(1, 65):
            padded = (rows + 7) // 8 * 8
            # acc, broadcast, output, double-buffered weights and inputs, transpose
            end = padded * (64 * 6 + 8 * 8 * 4) + 2 * 32 * 64 * 6 + padded * 32 * 16
            self.assertLessEqual(end, 104 * 1024)
            self.assertLessEqual(128 * 1024 + padded * 64 * 4, 176 * 1024 - 512)
            table = [r * 32 * 4 for r in range(padded)]
            for k in (1, 2, 4, 8, 16):
                table += [v + 4 * k for v in table]
            self.assertEqual(table, [(r * 32 + k) * 4 for k in range(32) for r in range(padded)])
            steps = 8
            for k in range(0, 32, steps):
                start = k * padded
                offsets = [start + 8 * rep + lane for rep in range(steps * padded // 8) for lane in range(8)]
                self.assertEqual(offsets, list(range(start, start + steps * padded)))

    def test_staged_output(self):
        for t in range(1, 65):
            for n in (1, 2, 4, 8, 16, 32, 64, 128):
                for d in (64, 128, 256):
                    for cores in (2, 32, 40, 48, 64):
                        width = n * 512
                        live = t * (1536 + n * (d + 64))
                        hold = (live + width - 1) // width
                        tiles = (8 * n + cores - 1) // cores
                        if (width < 1536 + max(512, n * (d + 64)) or
                                tiles * hold * 128 > 28 * 1024):
                            continue
                        self.assertLessEqual(hold, t)
                        self.assertGreaterEqual(hold * width, live)
                        self.assertLessEqual(t * (1536 + (512 if n == 4 else 576)), width * t)
                        if n == 4:
                            self.assertEqual(d, 64)
                            self.assertEqual(t * (n - 1) * 64 + t * 64, t * n * 64)
                        for core in range(min(cores, n * 8)):
                            count = len(range(core, n * 8, cores))
                            self.assertLessEqual(146 * 1024 + count * hold * 128, 176 * 1024 - 512)

    def test_replay_offsets(self):
        for groups in range(1, 5):
            steps = 16 if groups == 1 else (8 if groups == 2 else 4)
            self.assertLessEqual(steps * groups * 64 * 4, 4096)
            for w in (64, 96, 128):
                for k in range(0, 32, steps):
                    for j in range(steps):
                        self.assertLess((95 * 32 + k + j) * 4, 12 * 1024)
                        self.assertLess(((k + j) * w + w - 1) * 4, 16 * 1024)

    def test_narrow_s2_stripes(self):
        for heads in (1, 2, 3, 4):
            for t in range(1, 65):
                batch = t * heads // 3
                if not batch:
                    continue
                for cores in (24, 32, 40, 48, 64):
                    for d in (64, 128, 256):
                        groups = heads * (d + 64) // 64
                        workers = cores // groups if t >= 48 else 1
                        step = workers * 8
                        height = (min(t, batch) + step - 1) // step * 8
                        for start in range(0, t, batch):
                            rows = min(batch, t - start)
                            visits = [0] * (rows * groups)
                            for core in range(cores):
                                stripe, col = divmod(core, groups)
                                first = stripe * height
                                for r in range(first, min(first + height, rows)):
                                    visits[r * groups + col] += 1
                            self.assertEqual(visits, [1] * (rows * groups))
                            self.assertLessEqual(162 * 1024 + (start + rows) * 128, 170 * 1024)

    def test_narrow_projection(self):
        for heads in (1, 2, 4):
            for t in range(1, 65):
                capacity = t * heads * 512
                if capacity < 1536:
                    continue
                batch = capacity // 1536
                covered = []
                for start in range(0, t, batch):
                    rows = min(batch, t - start)
                    self.assertLessEqual(rows * 1536, capacity)
                    covered.extend(range(start, start + rows))
                self.assertEqual(covered, list(range(t)))
                for cores in (24, 32, 40, 48):
                    for core in range(cores):
                        groups = list(range(core, 33, cores))
                        self.assertLessEqual(146 * 1024 + len(groups) * t * 128, 162 * 1024)
                        self.assertLessEqual(162 * 1024 + t * 128, 176 * 1024 - 512)
                        for i, group in enumerate(groups):
                            self.assertEqual(i, group // cores)
                        self.assertLessEqual(len(range(core, heads * 8, cores)), 2)
                for d in (64, 128, 256):
                    self.assertLessEqual(heads * (d + 64) // 64, 24)
                    self.assertLessEqual(heads * (d + 64) * t, capacity)

    def test_split_rings(self):
        # Independent oracle: enumerate all core splits for each depth.
        for cores in (20, 24):
            for block in (32 * 128, 96 * 128):
                for query_slots in (0, 1, cores - 1, cores, cores * 6):
                    for rope_slots in (0, 1, cores - 1, cores, cores * 6):
                        for delta in (-1, 0, 1):
                            free = query_slots * block + delta
                            rope = rope_slots * block
                            actual = None
                            for depth in range(6, 0, -1):
                                size = depth * block
                                split = min(free // size, cores)
                                if split >= 0 and (cores - split) * size <= rope:
                                    actual = (depth, split)
                                    break
                            expected = max(((d, k) for d in range(1, 7)
                                            for k in range(cores + 1)
                                            if k * d * block <= free
                                            and (cores - k) * d * block <= rope), default=None)
                            self.assertEqual(actual, expected)

    def test_overlapping_prefix(self):
        for d in (64, 128, 256):
            for count in range(1, 65):
                data = bytearray(count * 512)
                for i in range(count):
                    start = i * (d + 64)
                    data[start:start + d] = bytes([i + 1]) * d
                packed = [data[i * (d + 64):i * (d + 64) + d] for i in range(count)]
                for i, row in enumerate(packed):
                    data[i * 512:i * 512 + d] = row
                for i in range(count):
                    self.assertEqual(data[i * 512:i * 512 + d], bytes([i + 1]) * d)

    def test_expansion_waves(self):
        for d in (64, 128, 256):
            for n in (1, 2, 4, 8, 16, 32, 64):
                for t in (48, 63, 64, 65, 95, 96, 127, 1024, 4096):
                    end = t * n
                    moved = 0
                    while end > 64:
                        begin = (end * (d + 64) + 511) // 512
                        self.assertLess(begin, end)
                        self.assertGreaterEqual(begin * 512, end * (d + 64))
                        self.assertLessEqual((end - 1) * 512 + d, t * n * 512)
                        for cores in (40, 48):
                            per = (end - begin + cores - 1) // cores
                            covered = 0
                            for start in range(begin, end, per):
                                stop = min(start + per, end)
                                for i in range(start, stop, 128):
                                    count = min(stop - i, 128)
                                    self.assertLessEqual(count * d * 2, 72 * 1024)
                                    covered += count
                            self.assertEqual(covered, end - begin)
                        moved += end - begin
                        end = begin
                    self.assertLessEqual(end * d * 2, 32 * 1024)
                    self.assertEqual(moved + end, t * n)

    def test_cached_head_slices(self):
        for rows in range(1, 97):
            padded = (rows + 15) // 16 * 16
            slices = [range(k * padded, (k + 64) * padded) for k in range(0, 256, 64)]
            self.assertLessEqual(slices[-1].stop * 2, 48 * 1024)
            self.assertEqual(sum(map(len, slices)), padded * 256)
            for left, right in zip(slices, slices[1:]):
                self.assertEqual(left.stop, right.start)

    def test_contiguous_copy(self):
        for cores in (2, 40, 48, 64):
            for n in (16, 32, 48, 128, 1024, 8192, 8208, 65536):
                per = (n + cores - 1) // cores
                copied = []
                for core in range(cores):
                    end = min(n, (core + 1) * per)
                    for start in range(core * per, end, 32):
                        copied.extend(range(start, min(end, start + 32)))
                self.assertEqual(copied, list(range(n)))


if __name__ == '__main__':
    unittest.main()
