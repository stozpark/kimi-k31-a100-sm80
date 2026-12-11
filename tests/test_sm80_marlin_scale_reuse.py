"""Host model of the exact two-subtile scale register lifetime, not CUDA."""
import itertools
import random
import unittest


GEOMETRIES = ((128, 128, 256), (64, 128, 128), (128, 64, 128))


def expand(raw):
    # Opaque deterministic representation of 8 distinct expanded values.
    # This models dataflow, NOT the CUDA E8M0 -> BF16 implementation.
    return tuple((x, i, "expanded") for i, x in enumerate(raw))


def schedule(tiles, warp_row, lane, reuse, seed):
    rng = random.Random(seed)
    # Each fetched group is distinct across tile and warp. Include a final
    # unused lookahead to model the stock pipeline's tail prefetch.
    shared = [[tuple(rng.randrange(256) for _ in range(8))
               for _ in range(warp_row + 1)] for _ in range(tiles + 1)]
    frag = [None, None]
    source = [None, None]
    out = []
    converts = 0

    def fetch(k, tile):
        nonlocal converts
        if k % 2 == 0:
            raw = shared[tile][warp_row]
            frag[0] = expand(raw) if reuse else raw
            source[0] = (tile, warp_row, lane)
            if reuse and tile < tiles:
                converts += 1
        else:
            frag[1] = tuple(frag[0])
            source[1] = source[0]

    fetch(0, 0)
    for tile in range(tiles):
        fetch(1, tile)
        assert source[0] == (tile, warp_row, lane)
        if not reuse:
            frag[0] = expand(frag[0])
            converts += 1
        out.append((source[0], frag[0]))
        # Actual kernel fetches k+1=2 from the next stage BEFORE matmul(1).
        fetch(2, tile + 1)
        assert source[1] == (tile, warp_row, lane)
        if not reuse:
            frag[1] = expand(frag[1])
            converts += 1
        out.append((source[1], frag[1]))
    return out, converts


class ScaleReuse(unittest.TestCase):
    def test_three_geometry_guard(self):
        for tk, tn, threads in GEOMETRIES:
            stride = tn * 16 // 8 // 4
            iters = stride * (tk // 16) // threads
            self.assertEqual(iters, 2)
            self.assertGreater(tk // 16, 2)
            self.assertEqual(threads // 32 // (tn // 64), tk // 32)

    def test_register_lifetime(self):
        cases = 0
        for tk, tn, threads in GEOMETRIES:
            warp_rows = threads // 32 // (tn // 64)
            for tiles, warp, lane, seed in itertools.product(
                    (1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 33),
                    range(warp_rows), (0, 4, 12, 28), (0, 1, 2)):
                a, ac = schedule(tiles, warp, lane, False, seed)
                b, bc = schedule(tiles, warp, lane, True, seed)
                self.assertEqual(a, b)
                self.assertEqual((ac, bc), (2*tiles, tiles))
                cases += 1
        self.assertEqual(cases, 1320)


if __name__ == "__main__":
    unittest.main()
