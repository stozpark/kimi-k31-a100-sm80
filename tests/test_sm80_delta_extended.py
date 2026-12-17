import itertools
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT/"overlay/vllm/v1/attention/ops"
with patch.object(sys,"path",[str(ROOT/"scripts")]+sys.path):
    prefix = NS(**runpy.run_path(str(ROOT/"scripts/check_image_prefix.py")))
audit = NS(**runpy.run_path(str(OPS/"sm80_indexer_audit.py")))
shard = NS(**runpy.run_path(str(OPS/"sm80_prefill_shard.py")))


class Delta(unittest.TestCase):
    def test_decode_opt_in(self):
        launch = NS(**runpy.run_path(str(ROOT/"scripts/launch.py")))
        flags = "--layout 4n-tp8-pp4 --head localhost --rank 0 --model x".split()
        self.assertFalse(launch.parser().parse_args(flags).decode_single_page)
        launch.command(launch.parser().parse_args(flags+["--decode-single-page"]))
        with self.assertRaises(ValueError):
            launch.command(launch.parser().parse_args(flags+["--decode-single-page","--mqa-pair"]))

    def test_all_four_way_cutoffs(self):
        # Enumerate every size-two selection, in both orders, for 81 scores.
        choices = list(itertools.permutations(range(4),2))
        ids = torch.tensor(choices,dtype=torch.int32)
        for values in itertools.product((-1.,0.,1.),repeat=4):
            scores = torch.tensor(values).repeat(len(ids),1)
            optimum = max(sum(values[i] for i in pair) for pair in choices)
            good = [sum(values[i] for i in pair)==optimum for pair in choices]
            valid,ties = audit.row_selection(scores,[4]*len(ids),ids)
            self.assertEqual(valid,good)
            # Two permutations of a single winning set are order-only.
            ambiguous = sum(good)>2
            self.assertTrue(all(t==ambiguous for t,g in zip(ties,good) if g))
            winning = ids[good]
            ref = winning[:1].expand_as(winning)
            stats = shard.selection_delta(ref,winning,[ambiguous]*len(winning))
            self.assertEqual(stats["ordered_equal"],1)
            self.assertEqual(stats["order_only"],1)
            self.assertEqual(stats["unique_set_changed"],0)
            self.assertEqual(stats["tied_set_changed"],len(winning)-2)

    def test_tie_can_change_attention(self):
        # Equal selector score does not constrain either value vector.
        v = torch.tensor([0.,-1.,1.])
        self.assertNotEqual(v[[0,1]].mean(),v[[0,2]].mean())

    def test_image_swap_and_partial_hit(self):
        cases = prefix.CASES + prefix.MULTI
        ref=[dict(answer=w,n=7400,ids=[i],cached=0,finish="stop") for i,(w,_) in enumerate(cases)]
        rows=[dict(r,cached=hit) for r,hit in zip(ref,[0,5120,0,5120,5120,0,5120,5120,0,7040,1920,0,7040],strict=True)]
        prefix.check(rows,ref,multi=True)
        payloads = [prefix.content_for(i,w,c,"same") for i,(w,c) in enumerate(cases)]
        self.assertEqual(payloads[8],payloads[9])
        self.assertEqual(payloads[8][:3],payloads[10][:3])
        self.assertNotEqual(payloads[8][3],payloads[10][3])
        self.assertEqual(payloads[8][1],payloads[11][3])
        for i,hit in [(10,0),(10,7040),(11,7040),(12,0)]:
            bad=rows.copy()
            bad[i]=dict(rows[i],cached=hit)
            with self.assertRaises(ValueError):
                prefix.check(bad,ref,multi=True)
