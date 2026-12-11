"""Host-only SM80 M8 register liveness and B layout checks; no CUDA."""
import collections
import itertools
import unittest

GEOMETRIES = ((128, 128, 256), (64, 128, 128), (128, 64, 128))


def register_pipeline(length, row, skip):
    """Four stages, two subtiles, stock lookahead order; symbolic operands."""
    shared = [None] * 4
    regs = [None, None]
    reads = 0
    commits = waits = 0
    consumed = []

    def fill(tile):
        nonlocal commits
        commits += 1  # stock commits even empty groups
        if tile < length:
            shared[tile % 4] = row + tile

    def load(tile, sub):
        nonlocal reads
        reads += 1
        source = shared[tile % 4]
        # The stock final lookahead can read a stale slot. Its value is dead.
        regs[sub] = (source, sub, source)

    for tile in range(3):
        fill(tile)
    waits += 1
    load(0, 0)
    for tile in range(length):
        load(tile, 1)
        fill(tile + 3)
        waits += 1
        consumed.append(regs[0])
        if not skip or tile + 1 < length:
            load(tile + 1, 0)
        consumed.append(regs[1])
    return consumed, reads, commits, waits


def slices(parallel, k_tiles, n_tiles, grid):
    """DP full columns plus intersections of SK stripe with each column."""
    total = parallel * n_tiles
    p2 = total
    if total > grid:
        p2 = total % grid
        if p2 * 3 <= grid:
            p2 += grid
    p1 = total - p2
    width = (k_tiles * p2 + grid - 1) // grid
    for cta in range(grid):
        for col in range(cta, p1, grid):
            yield col, 0, k_tiles
        lo = min(cta * width, k_tiles * p2)
        hi = min((cta + 1) * width, k_tiles * p2)
        while lo < hi:
            col, row = divmod(lo, k_tiles)
            length = min(hi - lo, k_tiles - row)
            yield p1 + col, row, length
            lo += length


class TailLoad(unittest.TestCase):
    def test_register_liveness(self):
        cases = 0
        for length, row in itertools.product(range(1, 258), (0, 1, 7, 31, 63)):
            a, ar, ac, aw = register_pipeline(length, row, False)
            b, br, bc, bw = register_pipeline(length, row, True)
            expected = [(row + i, sub, row + i) for i in range(length)
                        for sub in (0, 1)]
            self.assertEqual(a, expected)
            self.assertEqual(b, expected)
            self.assertEqual((ar, br), (2 * length + 1, 2 * length))
            self.assertEqual((ac, aw), (bc, bw))
            cases += 1
        self.assertEqual(cases, 1285)

    def test_dp_sk_partition(self):
        cases = 0
        for parallel, k, n, grid in itertools.product(
                (1, 16, 32, 80, 128), (2, 4, 12, 28, 56, 112),
                (1, 2, 4, 8, 48, 112), (108, 216, 324, 432)):
            coverage = collections.defaultdict(list)
            for col, row, length in slices(parallel, k, n, grid):
                coverage[col].append((row, row + length))
            self.assertEqual(len(coverage), parallel * n)
            for col in range(parallel * n):
                stop = 0
                for lo, hi in sorted(coverage[col]):
                    self.assertEqual(lo, stop)
                    self.assertGreater(hi, lo)
                    stop = hi
                self.assertEqual(stop, k)
            cases += 1
        self.assertEqual(cases, 720)

    def test_b_layout(self):
        cases = 0
        for (tk, tn, threads), n_factor, col, row, expert in itertools.product(
                GEOMETRIES, (1, 3, 8), (0, 1, 2), (0, 1, 7), (0, 1, 383)):
            if col >= n_factor:
                continue
            stride = tn // 2
            g_stride = tn * n_factor // 2
            k_blocks = tk // 16
            stage = stride * k_blocks
            self.assertEqual(stage // threads, 2)
            base = expert * (tk * 16) * (tn * n_factor) // 32
            base += col * stride + row * k_blocks * g_stride
            writes = {}
            for i in range(2):
                for t in range(threads):
                    writes[i * threads + t] = (base + g_stride * (t // stride)
                                                + t % stride
                                                + i * g_stride * (threads // stride))
            reads = set()
            for sub in (0, 1):
                for t in range(threads):
                    offset = sub * stride + t + (t // stride) * stride
                    reads.add(offset)
                    k_row = (offset // stride)
                    n_col = offset % stride
                    self.assertEqual(writes[offset], base + k_row * g_stride + n_col)
                # Each 8-lane, 128B vector-load segment uses each 4B bank once.
                for t in range(0, threads, 8):
                    offsets = [sub * stride + x + (x // stride) * stride
                               for x in range(t, t + 8)]
                    banks = [(4 * x + w) % 32 for x in offsets for w in range(4)]
                    self.assertEqual(len(set(banks)), 32)
            self.assertEqual(reads, set(range(stage)))
            cases += 1
        self.assertEqual(cases, 189)


if __name__ == "__main__":
    unittest.main()
