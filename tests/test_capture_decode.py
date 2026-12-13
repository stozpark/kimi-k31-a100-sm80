import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from capture_decode import prepare, stream_usage, capture

PAYLOAD=dict(model='kimi-k31',prompt=[1,2,3],max_tokens=2,add_special_tokens=False,ignore_eos=True,temperature=0)


def sse(obj): return ('data: '+json.dumps(obj)+'\n\n').encode()


def stream(usage=True):
    return [sse(dict(choices=[dict(index=0,text='x',finish_reason=None)])),
            sse(dict(choices=[dict(index=0,text='',finish_reason='length')])),
            sse(dict(choices=[],usage=dict(prompt_tokens=3,completion_tokens=2,total_tokens=5))) if usage else b'\n',
            b'data: [DONE]\n\n']


class Response:
    status=200
    def __init__(self,rows=()): self.rows=rows
    def __enter__(self): return self
    def __exit__(self,*a): return False
    def __iter__(self): return iter(self.rows)


class Capture(unittest.TestCase):
    def test_prompt_digest_and_options(self):
        a,sha=prepare(PAYLOAD)
        self.assertTrue(a['stream'])
        self.assertEqual(a['prompt'],[1,2,3])
        self.assertEqual(sha,prepare(dict(reversed(list(PAYLOAD.items()))))[1])
        self.assertNotEqual(sha,prepare(dict(PAYLOAD,prompt=[1,2,4]))[1])
        for delta in (dict(prompt='text'),dict(prompt=[True]),dict(add_special_tokens=True),dict(n=2),dict(ignore_eos=False),dict(truncate_prompt_tokens=2),dict(return_token_ids=True)):
            with self.subTest(delta=delta),self.assertRaises(ValueError): prepare(dict(PAYLOAD,**delta))

    def test_actual_usage_and_incomplete(self):
        self.assertEqual(stream_usage(stream(),3,2)['completion_tokens'],2)
        for rows in (stream(False),stream()[:-1],stream()[1:2],stream()[:2]+[sse(dict(usage=dict(prompt_tokens=2,completion_tokens=2,total_tokens=4))),stream()[-1]]):
            with self.assertRaises(ValueError): stream_usage(rows,3,2)

    def test_capture_always_stops(self):
        calls=[]
        def post(base,path,payload,timeout):
            calls.append(path)
            return Response(stream() if path=='/v1/completions' else ())
        with patch('capture_decode.post',side_effect=post):
            r=capture('http://localhost',PAYLOAD,'test',8,20,10)
        self.assertEqual(calls,['/start_profile','/v1/completions','/stop_profile'])
        self.assertEqual(r['prompt_tokens'],3)
        calls.clear()
        def bad(base,path,payload,timeout):
            calls.append(path)
            if path=='/v1/completions': raise RuntimeError('failed')
            return Response()
        with patch('capture_decode.post',side_effect=bad),self.assertRaises(RuntimeError): capture('http://localhost',PAYLOAD,'test',8,20,10)
        self.assertEqual(calls,['/start_profile','/v1/completions','/stop_profile'])

if __name__=='__main__': unittest.main()
