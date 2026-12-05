import json, pathlib, sys, tempfile, unittest
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'scripts'))
import launch, rank
class Tests(unittest.TestCase):
    def args(self,layout='3n-tp8-pp3',extra=()):
        return launch.parser().parse_args(['--layout',layout,'--rank','0','--head','10.1.0.1','--model','/models/kimi',*extra])
    def test_base(self):
        cmd=launch.command(self.args()); self.assertEqual(cmd[cmd.index('--pipeline-parallel-size')+1],'3'); self.assertIn('--enforce-eager',cmd)
    def test_worker(self):
        a=self.args(); a.rank=2; self.assertIn('--headless',launch.command(a))
    def test_4nodes(self):
        cmd=launch.command(self.args('4n-tp16-pp2')); self.assertEqual(cmd[cmd.index('--tensor-parallel-size')+1],'16')
    def test_spec_guard(self):
        with self.assertRaises(ValueError): launch.command(self.args(extra=['--spec','7','--draft','/draft']))
    def test_spec_pass(self):
        c=launch.command(self.args('4n-tp16-pp2',['--spec','5','--draft','/draft','--experimental-spec-pp'])); self.assertEqual(json.loads(c[c.index('--speculative-config')+1])['num_speculative_tokens'],5)
    def test_tp_guard(self):
        with self.assertRaises(ValueError): launch.command(self.args('3n-tp24-pp1'))
    def test_rank(self):
        with tempfile.TemporaryDirectory() as d:
            for label,tpot in [('slow',50),('fast',20),('bad',1)]:
                for i in range(3):
                    v={'median_tpot_ms':tpot,'p95_tpot_ms':2*tpot,'median_ttft_ms':100,'completed':8,'total_output':4096,'failed':int(label=='bad')}
                    pathlib.Path(d,f'{label}-i4096-c1-r{i}.json').write_text(json.dumps(v))
            self.assertEqual([r['label'] for r in rank.rank(d,4096,512,3)],['fast','slow'])
    def test_missing(self):
        with tempfile.TemporaryDirectory() as d: self.assertEqual(rank.rank(d,4096,512,3),[])
if __name__=='__main__': unittest.main()
