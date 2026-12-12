"""CPU model of routed A addresses and slice-scoped cache lifetime, not CUDA."""
import itertools
import unittest

GEOMETRIES = ((128, 128, 256), (64, 128, 128), (128, 64, 128))


def fetches(length):
    # Actual stock four-stage start_pipes / main-loop schedule. Only
    # pred=true fetch_to_shared calls perform A loads; empty commits remain.
    calls = [(i, 0, i, i < length) for i in range(3)]
    remaining = length
    base = 3
    while remaining:
        for pipe in range(4):
            calls.append(((pipe + 3) % 4, base, pipe, remaining >= 4))
            remaining -= 1
            if remaining == 0:
                break
        base += 4
    return calls


def geometry(tk, threads):
    delta = tk // 8
    rows = threads // delta
    iters = (delta * 16 + threads - 1) // threads
    return delta, rows, iters


def addresses(tk, threads, width, start, length, ids, top_k, valid):
    delta, rows, iters = geometry(tk, threads)
    stride = width // 8
    derived = [x // top_k for x in ids]
    cached = [(derived[t // delta] * stride if t // delta < 8 else 0)
              for t in range(threads)]
    checked = 0
    for pipe, base, off, pred in fetches(length):
        if not pred:
            continue
        for t in range(threads):
            col = delta * (start + base) + t % delta
            for i in range(iters):
                # Stock uses the runtime stride quotient and shared row ID.
                row = (stride * rows) // stride * i + t // delta
                sorted_row = derived[row] if row < 8 else 0
                old = sorted_row * stride + col + delta * off
                # Candidate computes first row's base once per active slice.
                new_row = rows * i + t // delta
                new = (cached[t] if i == 0 else 0) + col + delta * off
                assert (row, old, row < valid) == (new_row, new, new_row < valid)
                # Exact same destination and predicate, including M8 padding.
                wr = threads * i + t
                shared = delta * (wr // delta) + ((wr % delta) ^ ((wr // delta) % 8))
                if row < valid:
                    assert 0 <= shared < delta * 8
                    expected_col = delta * (start + base + off) + t % delta
                    assert 0 <= expected_col < stride
                    assert old % stride == expected_col
                    assert 0 <= old < 2**63
                checked += 1
    return checked


class ARowBase(unittest.TestCase):
    def test_geometry_and_pipeline(self):
        for tk, tn, threads in GEOMETRIES:
            delta, rows, iters = geometry(tk, threads)
            self.assertGreaterEqual(rows, 8)
            self.assertLessEqual(iters, 2)
            self.assertEqual(delta * 8, threads if rows == 8 else threads // 2)
        for length in range(1, 258):
            calls = fetches(length)
            active = [(p, b + o) for p, b, o, pred in calls if pred]
            self.assertEqual(active, [(i % 4, i) for i in range(length)])
            self.assertEqual(len(calls), length + 3)

    def test_addresses_and_refresh(self):
        slices = checks = 0
        for (tk, tn, threads), width, top_k, valid in itertools.product(
                GEOMETRIES, (128, 512, 1536, 7168, 16384), (1, 16), range(9)):
            tiles = width // tk
            for start, length in ((0, 1), (tiles // 2, min(5, tiles - tiles // 2)),
                                  (max(0, tiles - 17), min(17, tiles))):
                for epoch in (0, 1):
                    # Change row metadata at slice transitions, including
                    # repeated rows, padding and a wide synthetic 64-bit base.
                    limit = 128 if epoch == 0 else 2147483632
                    ids = [(i * 17 + epoch * 97 + 3) % limit if i < valid else limit
                           for i in range(8)]
                    if epoch and valid:
                        ids[0] = limit - 1
                    checks += addresses(tk, threads, width, start, length, ids, top_k, valid)
                    slices += 1
        self.assertEqual(slices, 1620)
        self.assertEqual(checks, 1760256)
        print(f"modeled slices={slices}, address/predicate checks={checks}")


if __name__ == "__main__":
    unittest.main()
