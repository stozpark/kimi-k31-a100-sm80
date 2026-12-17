import ast
import unittest
from pathlib import Path
import runpy
from types import SimpleNamespace
launch = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/launch.py")))

class PagedRows(unittest.TestCase):
    def test_flags(self):
        def render(extra):
            args = ("--layout 4n-tp8-pp4 --head localhost --model dummy --rank 0 "
                    "--seqs 1 --text-only --prefill-paged-kv guarded --graph decode "
                    "--prefill-shard guarded-rows "+extra)
            return launch.command(launch.parser().parse_args(args.split()))
        render("--prefill-key-reuse")
        render("--prefill-key-reuse --paged-owner-trial")
        for invalid in ("--prefill-paged-kv off", "--prefill-shard off", "--prefill-paged-kv shadow"):
            with self.assertRaisesRegex(ValueError, "paged-owner-trial"):
                render("--prefill-key-reuse --paged-owner-trial "+invalid)
        render("--prefill-key-reuse --graph eager --prefill-paged-kv shadow --prefill-shard shadow-rows")
        for extra in ["","--prefill-key-reuse --prefill-score-block 32768",
                      "--prefill-key-reuse --prefill-paged-kv shadow",
                      "--prefill-key-reuse --prefill-shard guarded"]:
            with self.assertRaises(ValueError):
                render(extra)

    def test_partition(self):
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root/"overlay/vllm/v1/attention/ops/sm80_prefill_shard.py").read_text())
        fn = next(n for n in tree.body if getattr(n,"name",None)=="row_partition")
        ns = {}
        exec(compile(ast.Module([fn],type_ignores=[]),"partition","exec"),ns)
        for rows in range(8,12289):
            pos = 0
            for rank in range(8):
                lo,hi,per = ns["row_partition"](rows, rank, 8)
                self.assertEqual(pos,lo)
                self.assertTrue(0 <= hi-lo <= per <= 1536)
                pos = hi
            self.assertEqual(pos,rows)
