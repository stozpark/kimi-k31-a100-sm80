import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import torch.distributed as dist

root=Path(__file__).resolve().parents[1]
ops=root/"overlay/vllm/v1/attention/ops"
launch=NS(**runpy.run_path(str(root/"scripts/launch.py")))
route=NS(**runpy.run_path(str(ops/"sm80_mm_route.py")))
validate=runpy.run_path(str(ops/"sm80_tp_indexer.py"))["validate_startup"]


class Multi(unittest.TestCase):
    def test_render(self):
        for n in range(2,9):
            for rank in range(4):
                for policy in ("fast","stock"):
                    args=f"""--rank {rank} --head localhost --model x --draft y --spec 4
                    --layout 4n-tp8-pp4 --experimental-spec-pp --graph decode --pack-dsa
                    --fused-markov --marlin-situ-qdq --seqs {n} --multi-seq-fallback
                    --image-{policy}-prefill --prefill-shard guarded-rows --prefill-key-reuse""".split()
                    cmd=launch.command(launch.parser().parse_args(args))
                    self.assertEqual(cmd[cmd.index("--max-num-seqs")+1],str(n))
                    cfg=json.loads(cmd[cmd.index("--compilation-config")+1])
                    self.assertEqual(cfg["decode_cudagraph_capture_request_sizes"], list(range(1,n+1)))
                    pref=launch.command(launch.parser().parse_args(args+["--prefix"]))
                    self.assertIn("--enable-prompt-tokens-details",pref)
                    self.assertIn("--enable-prefix-caching",pref)
        for bad in ("--seqs 1","--seqs 9","--mqa-pair","--prefill-paged-kv guarded"):
            with self.assertRaises(ValueError):
                launch.command(launch.parser().parse_args(args+bad.split()))

    def test_worker(self):
        tp=NS(world_size=8,cpu_group=None)
        modules={"vllm.distributed":NS(get_tp_group=lambda:tp),
                 "vllm.distributed.parallel_state":NS(get_world_group=lambda:tp,in_the_same_node_as=lambda *a,**k:[True]*8),
                 "vllm.logger":NS(init_logger=lambda name:NS(info=lambda *a:None)),
                 "vllm.platforms":NS(current_platform=NS(is_cuda=lambda:True,is_device_capability=lambda cc:cc==80))}
        pc=NS(tensor_parallel_size=8,pipeline_parallel_size=4,data_parallel_size=1,
              prefill_context_parallel_size=1,decode_context_parallel_size=1,enable_expert_parallel=False)
        cfg=NS(parallel_config=pc,scheduler_config=NS(max_num_seqs=8),cache_config=NS(enable_prefix_caching=False))
        env=dict(KIMI_SM80_MULTI_SEQ_FALLBACK="1",KIMI_SM80_IMAGE_STOCK="2",
                 KIMI_SM80_PREFILL_SHARD="guarded-rows",KIMI_SM80_PREFILL_KEY_REUSE="1")
        def gather(dst,item,group):
            dst[:]=[item]*len(dst)
        with patch.dict(sys.modules,modules),patch.dict(os.environ,env,clear=True),patch.object(dist,"all_gather_object",gather):
            validate(cfg)
            with patch.dict(os.environ,KIMI_SM80_IMAGE_SELECTIVE_REPAIR="1"):
                validate(cfg)
                for key,value in (("KIMI_SM80_MULTI_SEQ_FALLBACK","2"),("KIMI_SM80_IMAGE_STOCK","1")):
                    with patch.dict(os.environ,{key:value}),self.assertRaises(RuntimeError):
                        validate(cfg)
            with patch.dict(os.environ, KIMI_SM80_MULTI_SEQ_FALLBACK="2"):
                validate(cfg)
                cfg.cache_config.enable_prefix_caching=True
                validate(cfg)
            validate(cfg)
            with patch.dict(os.environ,KIMI_SM80_IMAGE_STOCK="1"):
                validate(cfg)
            cfg.cache_config.enable_prefix_caching=False
            for key in env:
                with patch.dict(os.environ,{key:"0"}),self.assertRaises(RuntimeError):
                    validate(cfg)

    def test_isolation(self):
        def step(keys,new=(),pre=(),resume=(),seen=0):
            return NS(finished_req_ids=set(),preempted_req_ids=pre,
                      scheduled_cached_reqs=NS(resumed_req_ids=resume),
                      scheduled_new_reqs=[NS(req_id=k,prompt_token_ids=[1],num_computed_tokens=seen,
                      mm_features=[NS(modality="image")] if k=="img" else []) for k in new],
                      num_scheduled_tokens=dict.fromkeys(keys,5))
        for n in range(2,9):
            r=route.TextRoute()
            keys=["img"]+list(range(n-1))
            self.assertTrue(r.select(step(["img"],["img"]),True))
            self.assertFalse(r.select(step(keys,keys[1:]),True))
            self.assertFalse(r.select(step(["img"]),True))
            self.assertTrue(r.select(step([0],[0]),True))
            self.assertFalse(r.select(step([0],resume=[0]),True))
            self.assertFalse(r.select(step(["img"],["img"],seen=640),True))
            self.assertFalse(r.select(step(keys,keys),True))

    def test_batch_admission(self):
        def req(key,seen=0):
            return NS(req_id=key,prompt_token_ids=[1],num_computed_tokens=seen,
                      mm_features=[NS(modality="image")] if key=="i" else [])
        for n in range(2,9):
            r=route.BatchRoute()
            ids=["i",*range(n-1)]
            def call(active,new=(),gone=(),resume=(),enc=None):
                return r.select(NS(finished_req_ids=gone,scheduled_new_reqs=new,
                    scheduled_encoder_inputs=enc,scheduled_cached_reqs=NS(resumed_req_ids=resume),
                    num_scheduled_tokens=dict.fromkeys(active,5)),True)
            self.assertTrue(call(ids,list(map(req,ids)),enc={"i":[0]}))
            self.assertTrue(r.image)
            self.assertTrue(call(ids[::-1]))
            self.assertFalse(call(ids,enc={0:[0]}))
            self.assertTrue(call(ids[1:],gone=["i"]))
            self.assertFalse(r.image)
            self.assertFalse(call(ids))
            self.assertFalse(call(ids,[req("i",640)]))
            self.assertTrue(call(ids,[req("i")]))
            self.assertFalse(call(ids,resume=["i"]))

    def test_batch_launch(self):
        for n in range(2,9):
            for mode,graph in (("shadow","eager"),("guarded","decode")):
                flags=f"""--layout 4n-tp8-pp4 --rank 0 --head localhost --model x --seqs {n}
                --multi-seq-prefill --image-fast-prefill --prefill-shard {mode}-rows
                --prefill-key-reuse --graph {graph}""".split()
                launch.command(launch.parser().parse_args(flags))
                cmd=launch.command(launch.parser().parse_args(flags+["--prefix"]))
                self.assertIn("--enable-prefix-caching",cmd)
                self.assertIn("--enable-prompt-tokens-details",cmd)
                for bad in ("--multi-seq-fallback","--seqs 9","--text-only"):
                    with self.assertRaises(ValueError):
                        launch.command(launch.parser().parse_args(flags+[ *bad.split() ]))


class Benchmark(unittest.TestCase):
    def test_stream_and_cache(self):
        with patch.object(sys,"path",[str(root/"scripts"),*sys.path]):
            import bench_multi_seq as bench
        lines=[b'data: {"choices":[{"delta":{"content":"red"},"token_ids":[2],"finish_reason":"stop"}]}',
               b'data: {"choices":[],"usage":{"completion_tokens":1,"prompt_tokens":5100}}',
               b'data: [DONE]']
        self.assertEqual(bench.stream(lines)["ids"],[2])
        with self.assertRaises(ValueError):
            bench.stream(lines[:-1])
        row=dict(answer="red",expected="red",image=True,finish="stop",ids=[2],cached=4480,
                 n=5100,start=1,end=2,ttft_ms=12,tpot_ms=None)
        with self.assertRaises(ValueError):
            bench.summarize([row],"changed",True)
        with self.assertRaises(ValueError):
            bench.summarize([dict(row,cached=None)],"repeat",True)
        stats=bench.summarize([row],"repeat",True,[dict(row,ids=[3])])
        self.assertEqual(stats["id_differences"],1)
        self.assertIsNone(stats["tpot_ms"])
        self.assertEqual(bench.summarize([dict(row,answer="blue")],"repeat",True)["image_accuracy"],0)

    def test_concurrent_replay(self):
        import tempfile
        with patch.object(sys,"path",[str(root/"scripts"),*sys.path]):
            import bench_multi_seq as bench
        from io import BytesIO, StringIO
        from contextlib import redirect_stdout
        from threading import Lock
        cache=set()
        lock=Lock()
        colors={bench.image(rgb):word for word,rgb in bench.CASES if rgb}
        def fake(req,timeout):
            content=json.loads(req.data)["messages"][0]["content"]
            answer=(colors[content[1]["image_url"]["url"]] if len(content)==3
                    else content[-1]["text"].split()[-1])
            with lock:
                hit=4480 if "--prefix" in sys.argv and req.data in cache else 0
                cache.add(req.data)
            events=[dict(choices=[dict(delta={},token_ids=[1])]),
                    dict(choices=[dict(delta=dict(content=answer),token_ids=[2],finish_reason="stop")]),
                    dict(choices=[],usage=dict(completion_tokens=2,prompt_tokens=5100,
                         prompt_tokens_details=dict(cached_tokens=hit)))]
            return BytesIO(b"".join(b"data: "+json.dumps(e).encode()+b"\n" for e in events)+b"data: [DONE]\n")
        with tempfile.TemporaryDirectory() as d, patch.object(bench,"urlopen",fake), \
                patch.dict(os.environ,VLLM_API_KEY="test"), redirect_stdout(StringIO()):
            for arm in ("off","on"):
                cache.clear()
                args=["bench","--base","http://localhost/v1","--repeats","1","--out",d+"/"+arm]
                if arm=="on":
                    args+=["--prefix","--reference",d+"/off"]
                with patch.object(sys,"argv",args):
                    bench.main()
            report=json.loads(Path(d+"/on").read_text())
            self.assertEqual(report["waves"]["8/0/changed"]["stats"]["long_hits"],4)
            self.assertEqual(report["waves"]["8/0/repeat"]["stats"]["long_hits"],8)
            with patch.object(sys,"path",[str(root/"scripts"),*sys.path]):
                from compare_multi_seq import compare
            control=json.loads(Path(d+"/off").read_text())
            key="C8/repeat/image"
            self.assertEqual(compare(control,report)[key]["status"],"INCONCLUSIVE")
            with self.assertRaises(ValueError):
                compare(control,control)
            import copy
            for run in (control,report):
                run["repeats"]=12
                for wave,group in list(run["waves"].items()):
                    for j in range(1,12):
                        run["waves"][wave.replace("/0/",f"/{j}/")]=copy.deepcopy(group)
            for j in range(1,12):
                report["waves"][f"8/{j}/repeat"]["rows"][0]["ids"]=[9]
            stats=compare(control,report)[key]
            self.assertEqual((stats["aa"],stats["ab"],stats["bb"]),(0,11,11))
            self.assertEqual(stats["status"],"REVIEW_EXCESS")
            report["waves"]["8/0/changed"]["rows"][0]["cached"]=5000
            with self.assertRaises(ValueError):
                compare(control,report)


class PrefixWorkloads(unittest.TestCase):
    def test_replay(self):
        import tempfile
        from io import StringIO
        from contextlib import redirect_stdout
        with patch.object(sys,"path",[str(root/"scripts"),*sys.path]):
            import bench_prefix_workloads as bench
        with tempfile.TemporaryDirectory() as d, redirect_stdout(StringIO()):
            for kind in ("image","coding","paired","soak"):
                for cached in (False, True):
                    path = d+"/"+kind
                    args=["bench",kind,"--base","http://localhost","--out",path+str(cached),"--repeats","1"]
                    if cached:
                        args+=["--reference",path+"False","--prefix"]
                    expected = iter(bench.workloads(kind,"test"))
                    def reply(a, messages):
                        key, _, answer, size, warm = next(expected)
                        if kind in ("coding","soak"):
                            self.assertEqual(len(messages), 2+2*int(key.split("/")[-1]))
                        n = max(12000,size)
                        return dict(n=n,answer=answer,finish="stop",ids=[1,2],ttft_ms=100,
                                    cached=n-512 if warm and a.prefix else 0)
                    with patch.object(sys,"argv",args),patch.object(bench,"request",reply):
                        bench.main()
                    data=json.loads(Path(path+str(cached)).read_text())
                    self.assertEqual(len(data["rows"]),8 if kind=="image" else 64 if kind=="soak" else 4)
                row = dict(n=131072,answer="red",finish="stop",cached=131000)
                with self.assertRaises(ValueError):
                    bench.check(row,"red",131072,False,True)
                with self.assertRaises(ValueError):
                    bench.check(row,"blue",131072,True,True)
                with self.assertRaises(ValueError):
                    bench.check(dict(row,cached=4096),"red",131072,True,True)

    def test_mixed_layout_bounds(self):
        import torch
        exercise=runpy.run_path(str(root/"tests/mixed_window.py"))["exercise"]
        def fill(q,kv,w,ks,ke,out):
            self.assertEqual(len(q),len(ks))
            self.assertEqual(len(q),len(out))
            self.assertTrue(torch.all(ke <= len(kv[0])))
            out.copy_(torch.arange(2048).expand_as(out))
        for n in range(2,9):
            for decode in (1,5,35):
                exercise(n,decode,4096,"cpu",fill)
        def corrupt(*args):
            fill(*args)
            args[-1]._base[0].zero_()
        with self.assertRaises(AssertionError):
            exercise(2,5,4096,"cpu",corrupt)


class Lifecycle(unittest.TestCase):
    def test_random_steps(self):
        import random
        for seed in range(20):
            rng=random.Random(seed)
            batch, single = route.BatchRoute(),route.TextRoute()
            live, blocked = {},set()
            singleton=None
            for _ in range(500):
                finished=set(rng.sample(list(live),rng.randint(0,len(live))))
                for rid in finished:
                    del live[rid]
                blocked-=finished
                preempt={i for i in live if rng.random()<.18}
                blocked|=preempt
                active=rng.sample(range(8),rng.randrange(1,9))
                active=[i for i in active if i not in preempt]
                new=[]
                for i in active:
                    if i not in live or i in blocked:
                        image=rng.choice([False,True])
                        seen=rng.choice([0,0,0,640])
                        new.append(NS(req_id=i,mm_features=[NS(modality="image")] if image else [],
                                      num_computed_tokens=seen,prompt_token_ids=[1]))
                        live[i]=(image,seen==0 and i not in blocked)
                step=NS(finished_req_ids=finished,preempted_req_ids=preempt,
                        scheduled_new_reqs=new,num_scheduled_tokens=dict.fromkeys(active,5))
                expected=bool(active) and all(live[i][1] for i in active)
                self.assertEqual(batch.select(step,True),expected)
                if expected:
                    self.assertEqual(batch.image,any(live[i][0] for i in active))
                if singleton in finished|preempt:
                    singleton=None
                if new or len(active)>1:
                    singleton=active[0] if len(active)==1 and expected else None
                if active and singleton not in active:
                    singleton=None
                self.assertEqual(single.select(step,True),bool(active) and singleton is not None)
                self.assertEqual(batch.blocked,blocked)
                self.assertEqual(single.blocked,blocked)

    def test_resend(self):
        for router in (route.TextRoute(),route.BatchRoute()):
            def call(new=False,finished=False,pre=False):
                return router.select(NS(finished_req_ids={"x"} if finished else set(),
                    preempted_req_ids={"x"} if pre else set(),
                    scheduled_new_reqs=[NS(req_id="x",mm_features=[],prompt_token_ids=[1],
                                            num_computed_tokens=0)] if new else [],
                    num_scheduled_tokens={"x":1} if new else {}),True)
            self.assertTrue(call(new=True))
            self.assertFalse(call(pre=True))
            self.assertFalse(call(new=True))
            self.assertTrue(call(new=True,finished=True))


class MixedReplicas(unittest.TestCase):
    def test_rank_rng_independence(self):
        import torch
        exercise = runpy.run_path(str(root/"tests/mixed_window.py"))["exercise"]
        replicas = []
        def capture(q, kv, weights, starts, ends, out):
            replicas.append(tuple(x.view(torch.uint8).clone()
                                  for x in (q, *kv, weights, starts, ends)))
            out.copy_(torch.arange(2048).expand_as(out))

        with torch.random.fork_rng(devices=[]):
            for rank in range(8):
                torch.random.default_generator.manual_seed(9000 + rank)
                state = torch.get_rng_state()
                exercise(2, 1, 4096, "cpu", capture)
                self.assertTrue(torch.equal(state, torch.get_rng_state()))
                for ref, actual in zip(replicas[0], replicas[-1], strict=True):
                    self.assertTrue(torch.equal(ref, actual), f"rank {rank}")

    def test_image_selective_options(self):
        base="--rank 0 --head localhost --model x --layout 4n-tp8-pp4 --prefill-key-reuse --image-selective-repair".split()
        for graph,mode in (("eager","shadow-rows"),("decode","guarded-rows")):
            args=base+["--graph",graph,"--prefill-shard",mode]
            for policy in ("--seqs 1","--seqs 8 --multi-seq-fallback --prefix"):
                launch.command(launch.parser().parse_args(args+["--image-fast-prefill"]+policy.split()))
            for policy in ("--image-stock-prefill","--seqs 8 --image-fast-prefill --multi-seq-prefill"):
                with self.assertRaises(ValueError):
                    launch.command(launch.parser().parse_args(args+policy.split()))
