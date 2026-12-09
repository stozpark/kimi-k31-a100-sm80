"""CPU algebra/indexing contracts, not Triton or CUDA execution."""
import math
import random
import struct
import unittest


def f32_bits(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def f32(bits):
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def codec_reference(bits):
    # Same saturating RNE encode rule, decoded by an independent E4M3 formula.
    x = f32(bits)
    sign = bits & 0x80000000
    if math.isnan(x):
        return sign | 0x7fc00000
    ax = min(abs(x), 448.)
    abits = f32_bits(ax)
    if ax >= 0.015625:
        code = ((abits + 0x7ffff + ((abits >> 20) & 1)) >> 20) - 960
    else:
        code = f32_bits(ax * 512. + 12582912.) - 0x4b400000
    exp, mant = code >> 3, code & 7
    value = mant / 512. if not exp else math.ldexp(1. + mant / 8., exp - 7)
    return sign | f32_bits(value)


def direct_round(bits):
    x = f32(bits)
    sign = bits & 0x80000000
    if math.isnan(x):
        return sign | 0x7fc00000
    ax = min(abs(x), 448.)
    abits = f32_bits(ax)
    normal = (abits + 0x7ffff + ((abits >> 20) & 1)) & 0x7ff00000
    sub_code = f32_bits(ax * 512. + 12582912.) - 0x4b400000
    sub = f32_bits(sub_code / 512.)
    return sign | (normal if ax >= 0.015625 else sub)


def align_reference(ids, experts, block):
    rows, groups = [], []
    for e in sorted(set(ids) & set(range(experts))):
        r = [i for i, x in enumerate(ids) if x == e]
        padded = (len(r) + block - 1) // block * block
        rows.extend(r + [len(ids)] * (padded - len(r)))
        groups.extend([e] * (padded // block))
    total = len(rows)
    return (rows + [len(ids)] * (len(ids) * block - total),
            groups + [-1] * (len(ids) - len(groups)), total)


def align_sorted(ids, experts, block):
    # Mirror key sort, boundary scan, cumulative padding and disjoint stores.
    c = len(ids)
    r = 1 << (c - 1).bit_length()
    keys = sorted((x if 0 <= x < experts else experts) * r + i
                  for i, x in enumerate(ids + [-1] * (r - c)))
    es = [k // r for k in keys]
    rows, groups = [c] * (c * block), [-1] * c
    start = cumulative = active = 0
    written = set()
    for i, key in enumerate(keys):
        e = es[i]
        if i == 0 or e != es[i-1]:
            start = i
        if e >= experts:
            continue
        last = i == r - 1 or e != es[i+1]
        pad = (- (i - start + 1)) % block if last else 0
        dst = i + cumulative
        for pos in range(dst, dst + 1 + pad):
            if pos in written:
                raise AssertionError('overlapping stores')
            written.add(pos)
        rows[dst] = key % r
        if dst % block == 0:
            groups[dst // block] = e
        active += 1
        cumulative += pad
    total = active + cumulative
    if written != set(range(total)):
        raise AssertionError('incomplete prefix')
    return rows, groups, total


class Tests(unittest.TestCase):
    def test_all_bf16_bits(self):
        for b in range(1 << 16):
            bits = b << 16
            self.assertEqual(direct_round(bits), codec_reference(bits))

    def test_random_fp32_and_ties(self):
        rng = random.Random(2718)
        values = [rng.getrandbits(32) for _ in range(50000)]
        grid = [m / 512. for m in range(8)]
        grid += [math.ldexp(1. + m / 8., e - 7)
                 for e in range(1, 16) for m in range(8)
                 if (e, m) != (15, 7)]
        for a, b in zip(grid, grid[1:]):
            middle = f32_bits((a + b) / 2.)
            for x in (middle - 1, middle, middle + 1):
                values.extend((x, x | 0x80000000))
        for bits in values:
            self.assertEqual(direct_round(bits), codec_reference(bits))

    def test_align_contract(self):
        rng = random.Random(897)
        for c in range(1, 129):
            for ids in ([0] * c, [-1] * c,
                        [i % 3 for i in range(c)],
                        [rng.randrange(-1, 897) for _ in range(c)],
                        [rng.randrange(16) for _ in range(c)]):
                self.assertEqual(align_sorted(ids, 896, 8),
                                 align_reference(ids, 896, 8))


if __name__ == '__main__':
    unittest.main()
