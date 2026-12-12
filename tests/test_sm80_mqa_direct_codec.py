"""Execute the direct codec's actual scalar AST, not compiled Triton/CUDA."""
import ast
import math
from pathlib import Path
import struct
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "overlay/vllm/v1/attention/ops/mqa_logits_triton.py"


class Word(int):
    def to(self, dtype, bitcast=False):
        if dtype == "u32" and not bitcast:
            return Word(self & 0xffffffff)
        if dtype == "u16" and not bitcast:
            return Word(self & 0xffff)
        if dtype == "bf16" and bitcast:
            return Word(self & 0xffff)
        raise AssertionError((dtype, bitcast))

    def __or__(self, other):
        return Word(int(self) | int(other))


def actual_codec():
    nodes = [n for n in ast.parse(SOURCE.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name == "_e4m3_to_bf16_exact"]
    assert len(nodes) == 1
    fn = nodes[0]
    fn.decorator_list = []
    tl = SimpleNamespace(uint32="u32", uint16="u16", bfloat16="bf16",
                         where=lambda cond, a, b: Word(a if cond else b))
    ns = {"tl": tl}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SOURCE), "exec"), ns)
    return ns[fn.name]


def exact_bf16_finite(code):
    sign = -1.0 if code & 128 else 1.0
    exp, mant = (code >> 3) & 15, code & 7
    if (code & 127) == 127:
        raise ValueError("NaN has no finite reference")
    value = (math.ldexp(mant, -9) if exp == 0 else
             math.ldexp(1 + mant / 8, exp - 7)) * sign
    f32 = struct.unpack("<I", struct.pack("<f", value))[0]
    assert f32 & 0xffff == 0  # all finite E4M3FN are exactly BF16
    return f32 >> 16


class DirectCodec(unittest.TestCase):
    def test_all_256_encodings(self):
        decode = actual_codec()
        finite = nans = 0
        for code in range(256):
            with self.subTest(code=hex(code)):
                bits = decode(Word(code))
                if code & 127 == 127:
                    # CPU checks classification, sign and the explicit
                    # payload only. Actual CUDA cast NaN bits may differ.
                    self.assertEqual(bits, 0x7fc0 | ((code & 128) << 8))
                    nans += 1
                else:
                    self.assertEqual(bits, exact_bf16_finite(code))
                    finite += 1
        self.assertEqual((finite, nans), (254, 2))
        self.assertEqual(decode(Word(0)), 0)
        self.assertEqual(decode(Word(128)), 0x8000)

    def test_all_scale_codes_reference(self):
        # OCP UE8M0 and the pinned Marlin bit-insertion helper are
        # different contracts at the endpoints. No proposed runtime change.
        mismatches = []
        for code in range(256):
            spec = (0x0040 if code == 0 else
                    0x7fc0 if code == 255 else code << 7)
            marlin = code << 7
            if spec != marlin:
                mismatches.append(code)
        self.assertEqual(mismatches, [0, 255])
        self.assertEqual(struct.unpack("<I", struct.pack("<f", 2.0 ** -127))[0] >> 16,
                         0x0040)


if __name__ == "__main__":
    unittest.main()
