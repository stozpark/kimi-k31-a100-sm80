from pathlib import Path
import runpy
import unittest
import contextlib
import io

root = Path(__file__).resolve().parents[1]/"scripts"
args = runpy.run_path(str(root/"serve_stable.py"))["arguments"]
launch = runpy.run_path(str(root/"launch.py"))


class Stable(unittest.TestCase):
    def test_profile(self):
        for rank in range(4):
            base = f"--model x --draft y --iface lo --head localhost --rank {rank}".split()
            a = launch["parser"]().parse_args(args(base))
            self.assertIn("--no-enable-prefix-caching", launch["command"](a))
            self.assertTrue(a.image_stock_prefill and a.prefill_key_reuse)
            self.assertFalse(a.image_fast_prefill or a.adaptive_spec)
            self.assertEqual(a.prefill_paged_kv, "off")
            for opt in ("--paged-owner-trial","--adaptive-trial","--decode-single-page","--image-fast-prefill","--prefix","--adaptive-spec",
                        "--small-m-warps=2","--prefill-paged-kv=guarded","--decode-direct-select"):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    args(base+[opt])
