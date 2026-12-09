import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from c1_metrics import parse_metrics, position_profile

class TestMetrics(unittest.TestCase):
    def test_parse(self):
        text='''vllm:spec_decode_num_drafts_total{engine="0"} 10
vllm:spec_decode_num_drafts_total{engine="1"} 20
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 5
vllm:spec_decode_num_accepted_tokens_per_pos_total{position="0",engine="1"} 6
vllm:spec_decode_num_verified_tokens_per_pos_total{position="1"} 15
vllm:spec_decode_other_total 123
'''
        self.assertEqual(parse_metrics(text),{'num_drafts':30.,'num_accepted_tokens_per_pos_0':11.,'num_verified_tokens_per_pos_1':15.})
    def test_position(self):
        d={'num_drafts':10,'num_accepted_tokens':7,'num_verified_tokens':18,'num_accepted_tokens_per_pos_0':5,'num_accepted_tokens_per_pos_1':2,'num_verified_tokens_per_pos_0':10,'num_verified_tokens_per_pos_1':8}
        rows=position_profile(d)
        self.assertEqual([r['survival'] for r in rows],[.5,.2])
        self.assertEqual(rows[1]['conditional'],.4)
        self.assertEqual(rows[1]['verified_fraction'],.8)
        self.assertIsNone(position_profile({'num_drafts':10}))
        d['num_accepted_tokens_per_pos_1']=6
        with self.assertRaises(ValueError): position_profile(d)
    def test_invalid(self):
        with self.assertRaises(ValueError): parse_metrics('vllm:spec_decode_num_drafts_total NaN')
        with self.assertRaises(ValueError): parse_metrics('vllm:spec_decode_num_accepted_tokens_per_pos_total 1')

if __name__=='__main__': unittest.main()
