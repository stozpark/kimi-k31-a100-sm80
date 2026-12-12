"""CPU-only stock KDA cache-policy tests; no Triton or CUDA execution."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "overlay/vllm/models/kimi_k3/nvidia/ops/third_party/kda/sm80_stock_cache.py"
spec = importlib.util.spec_from_file_location("sm80_stock_cache", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def good(**kw):
    base = dict(sm80=True, batch_invariant=False, fused_verify=False,
                fusion_plan=False, n=1, t=5, width=5, h=12, k=128, v=128,
                fp32_state=True, bf16_qkvo=True, gate_math=True,
                metadata_ok=True, same_device=True)
    return base | kw


class StockCache(unittest.TestCase):
    def test_geometry(self):
        count = 0
        for h in (6, 12, 24, 48, 96):
            for t in range(1, 6):
                self.assertTrue(m.eligible(**good(h=h,t=t)))
                count += 1
        self.assertEqual(count,25)

    def test_ineligible(self):
        cases = (dict(sm80=False),dict(batch_invariant=True),dict(fused_verify=True),
                 dict(fusion_plan=True),dict(n=0),dict(n=2),dict(t=0),dict(t=6),
                 dict(width=4),dict(width=6),dict(h=8),dict(k=64),dict(v=64),
                 dict(fp32_state=False),dict(bf16_qkvo=False),dict(gate_math=False),
                 dict(metadata_ok=False),dict(same_device=False))
        for kw in cases:
            with self.subTest(kw=kw):
                self.assertFalse(m.eligible(**good(**kw)))
                for mode in ("stream-store","stream-rw"):
                    self.assertEqual(m.resolve(mode,False),("",""))
                    with self.assertRaises(ValueError):
                        m.resolve(mode,False,explicit=True)
        self.assertEqual(len(cases),18)

    def test_hint_modes(self):
        expected = {"stock":("",""),"stream-store":("",".cs"),
                    "stream-rw":(".cg",".cs")}
        for mode,hints in expected.items():
            for explicit in (False,True):
                self.assertEqual(m.resolve(mode,True,explicit=explicit),hints)
                self.assertEqual(m.resolve("stock",False,explicit=explicit),("",""))
        for supported in (False,True):
            for explicit in (False,True):
                with self.assertRaises(ValueError):
                    m.resolve("unknown",supported,explicit=explicit)


if __name__ == "__main__":
    unittest.main()
