"""CPU model of MlaProlog cache partitioning, independent of the CANN SDK."""
import random
import unittest


def blocks(t, limit=96):
    count = (t + limit - 1) // limit
    rows = ((t + count - 1) // count + 7) // 8 * 8
    return [range(i, min(t, i + rows)) for i in range(0, count * rows, rows)]


class CacheSchedule(unittest.TestCase):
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
            steps = 4 // groups
            self.assertLessEqual(steps * groups * 64 * 4, 1024)
            for w in (64, 96, 128):
                for k in range(0, 32, steps):
                    for j in range(steps):
                        self.assertLess((95 * 32 + k + j) * 4, 12 * 1024)
                        self.assertLess(((k + j) * w + w - 1) * 4, 16 * 1024)

    def test_expansion_waves(self):
        for d in (64, 128):
            for n in (1, 2, 4, 8, 16, 32, 64):
                for t in (64, 65, 95, 96, 127, 1024, 4096):
                    end = t * n
                    moved = 0
                    while end > 1:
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
                                    self.assertLessEqual(count * d * 2, 32 * 1024)
                                    covered += count
                            self.assertEqual(covered, end - begin)
                        moved += end - begin
                        end = begin
                    self.assertEqual(moved, t * n - 1)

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
