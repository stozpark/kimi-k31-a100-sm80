#!/usr/bin/env python3
"""CPU-only exact-arithmetic checks, not executions of GPU kernels.

Reproduces the pinned upstream block-verifier equations (cumulative ratio,
residual mass, last successful prefix, recovery distribution), with rational
P and Q defined for every history. No PyTorch, CUDA or third-party dependency.
"""
from fractions import Fraction as F
from itertools import product, permutations
from collections import defaultdict
import random
import math
import struct

ZERO, ONE = F(0), F(1)

def prefixes(v, n):
    return product(range(v), repeat=n)

def prob(seq, dist):
    p = ONE
    for i, x in enumerate(seq):
        p *= dist[seq[:i]][x]
    return p

def complete(prefix, weight, length, p, v, out):
    if not weight:
        return
    if len(prefix) == length:
        out[prefix] += weight
        return
    for x in range(v):
        complete(prefix + (x,), weight * p[prefix][x], length, p, v, out)

def block_law(p, q, v, width):
    out = defaultdict(F)
    for draft in prefixes(v, width):
        q_path = prob(draft, q)
        if not q_path:
            continue
        a = [ONE]
        residual = []
        for i, x in enumerate(draft):
            h = draft[:i]
            residual.append(tuple(max(ZERO, a[i]*pi-qi)
                                  for pi, qi in zip(p[h], q[h])))
            a.append(min(ONE, a[i]*p[h][x]/q[h][x]))
        hprob = []
        for i in range(1, width):
            r = sum(residual[i])
            denom = r + ONE - a[i]
            hprob.append(r / denom if denom else ONE)
        hprob.append(a[width])
        # The implementation overwrites accepted_length on each success;
        # hence tau is the largest successful index, not the first failure.
        later_fail = ONE
        for tau in range(width, -1, -1):
            tau_prob = later_fail * (hprob[tau-1] if tau else ONE)
            if tau_prob:
                h = draft[:tau]
                if tau == width:
                    recovery = p[h]
                else:
                    r = sum(residual[tau])
                    assert r > 0, (draft, tau, a)
                    recovery = [z/r for z in residual[tau]]
                for x, px in enumerate(recovery):
                    complete(h+(x,), q_path*tau_prob*px, width+1, p, v, out)
            if tau:
                later_fail *= ONE-hprob[tau-1]
    return out

def test_block_law():
    rng = random.Random(20261216)
    cases = paths = 0
    for v in (2, 3):
        for width in (1, 2, 3, 4):
            for trial in range(32):
                def row():
                    integers = [rng.randrange(0, 7) for _ in range(v)]
                    if not sum(integers):
                        integers[rng.randrange(v)] = 1
                    return tuple(F(x, sum(integers)) for x in integers)
                p = {h:row() for i in range(width+1) for h in prefixes(v,i)}
                q = {h:row() for i in range(width) for h in prefixes(v,i)}
                if trial == 0:
                    q = {h:p[h] for h in q}
                got = block_law(p,q,v,width)
                for seq in prefixes(v,width+1):
                    assert got[seq] == prob(seq,p), (v,width,trial,seq,got[seq],prob(seq,p))
                    paths += 1
                assert sum(got.values()) == 1
                cases += 1
    return cases, paths

def test_scale_roundtrip():
    # E8M0 finite codes: 2**(code-127), code 255 is NaN.
    # BF16 exactly represents each resulting power of two, incl. exponent -127.
    for code in range(255):
        x = math.ldexp(1.0, code-127)
        f32_bits = struct.unpack('>I', struct.pack('>f',x))[0]
        assert f32_bits & 0xffff == 0
        bf16 = f32_bits >> 16
        decoded = struct.unpack('>f',struct.pack('>I',bf16 << 16))[0]
        assert decoded == x
        assert math.frexp(decoded)[1]-1+127 == code
    return 255

def test_marlin_device_decode():
    """Compare stock and overlay bit extraction in dequant.h:434-470,507-518.
    Compare the mathematical code mapping before/after bit operations.
    """
    def bf16(bits):
        return struct.unpack('>f',struct.pack('>I',bits<<16))[0]
    magnitudes=(0, 0.5, 1, 1.5, 2, 3, 4, 6)
    for code in range(16):
        q=code<<12
        bits=(q&0x8000)|((q&0x7000)>>6)
        got=bf16(bits)*math.ldexp(1.0,126)
        ref=(-1 if code&8 else 1)*magnitudes[code&7]
        assert got == ref, (code,got,ref)
    differences=[]
    for code in range(255):
        q=code<<8
        bits=(q&0xff00)>>1
        got=bf16(bits)
        ref=math.ldexp(1.0,code-127)
        if got!=ref: differences.append((code,got,ref))
    assert differences==[(0,0.0,math.ldexp(1.0,-127))]
    # BF16 can represent the right answer, even for a single E2M1 weight=1.
    assert bf16(0x0040)==math.ldexp(1.0,-127)
    # For weight=6 the expected scaled value is a normal BF16 value.
    assert bf16(0x0140)==6*math.ldexp(1.0,-127)
    for code in range(256):
        fixed = bf16((code << 7) | (64 if code in (0,255) else 0))
        assert math.isnan(fixed) if code == 255 else fixed == math.ldexp(1.,code-127)
    return 16, 256, differences


def test_dsa():
    rng = random.Random(317)
    def dot(a,b): return sum(x*y for x,y in zip(a,b))
    for _ in range(1000):
        q = [[F(rng.randint(-5,5),4) for _ in range(4)] for _ in range(3)]
        k = [F(rng.randint(-5,5),4) for _ in range(4)]
        w = [F(rng.randint(-5,5),3) for _ in range(3)]
        s = F(rng.randint(1,10),7)
        assert sum(wh*max(ZERO,dot(qh,[s*x for x in k])) for qh,wh in zip(q,w)) == s*sum(wh*max(ZERO,dot(qh,k)) for qh,wh in zip(q,w))
    # Mask/set identity with rational unnormalized attention weights.
    weights=[F(2),F(5),F(3),F(7)]
    values=[F(1),F(4),F(-2),F(8)]
    def attention(ids):
        return sum(weights[i]*values[i] for i in ids)/sum(weights[i] for i in ids)
    assert len({attention(ids) for ids in permutations(range(4))})==1
    for k in range(1,4):
        idx=range(4)
        groups=[list(idx[:k]),list(idx[k:])]
        merged=sum(sum(weights[i] for i in g)*attention(g) for g in groups)/sum(weights)
        assert merged==attention(idx)
    # Same exact selector score, different cutoff set -> different output.
    assert attention([0]) != attention([1])
    return 1000, 24, 3

def test_packing():
    rng = random.Random(323)
    for _ in range(1000):
        x=[F(rng.randint(-8,8),8) for _ in range(4)]
        a=[[F(rng.randint(-8,8),4) for _ in x] for _ in range(2)]
        b=[[F(rng.randint(-8,8),4) for _ in x] for _ in range(3)]
        f=lambda rows: [sum(t*u for t,u in zip(row,x)) for row in rows]
        packed=f(a+b)
        assert packed[:2]==f(a) and packed[2:]==f(b)
    return 1000

if __name__ == "__main__":
    print("BLOCK verification: exact cases / complete token paths =", test_block_law())
    print("E8M0 -> BF16 -> E8M0: all finite scales =", test_scale_roundtrip())
    print("Marlin device decode: E2M1 / opt-in exact E8M0 / default finite exceptions =", test_marlin_device_decode())
    print("DSA positive-scale folding / permutations / split merges =", test_dsa())
    print("Linear projection concatenation =", test_packing())
    print("All assertions passed; the E8M0 code-0 exception is an established counterexample.")
