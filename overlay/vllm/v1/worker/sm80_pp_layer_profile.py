# SPDX-License-Identifier: Apache-2.0
"""Debug-only eager Kimi layer timing; no scheduling or arithmetic changes."""
import json
import os
from contextlib import contextmanager

import torch


def parse_config(raw):
    if raw == "off":
        return None
    x = json.loads(raw)
    required = {"label","phase","every","limit","low","high"}
    if (not isinstance(x,dict) or not required <= set(x) <= required|{"components"}
            or type(x.get("components",False)) is not bool
            or not isinstance(x["label"],str) or not x["label"]
            or len(x["label"]) > 128 or x["phase"] not in ("prefill","decode")
            or any(type(x[k]) is not int for k in ("every","limit","low","high"))
            or not 1 <= x["every"] <= 1000000 or not 1 <= x["limit"] <= 1000000
            or not 0 <= x["low"] <= x["high"] <= 2**30):
        raise ValueError("invalid PP layer profile configuration")
    return x


def scheduled_shape(s):
    """C1 scheduling metadata only; context is a scheduler-side proxy."""
    if len(s.num_scheduled_tokens) != 1:
        return None
    req, rows = next(iter(s.num_scheduled_tokens.items()))
    if rows < 1 or rows != s.total_num_scheduled_tokens:
        return None
    spec = len(s.scheduled_spec_decode_tokens.get(req, ()))
    new = [x for x in s.scheduled_new_reqs if x.req_id == req]
    cached = s.scheduled_cached_reqs
    if len(new) == 1:
        before = new[0].num_computed_tokens
        phase = "prefill"
    elif not new and req in cached.req_ids:
        i = cached.req_ids.index(req)
        before = cached.num_computed_tokens[i]
        phase = "prefill" if cached.num_output_tokens[i] == 0 and not spec else "decode"
    else:
        return None
    if before < 0 or (phase == "prefill" and spec):
        return None
    return dict(phase=phase,rows=rows,context_before=before,
                context_after=before+rows,spec_tokens=spec)


class LayerProfiler:
    def __init__(self, model, config, device, *, emit=None):
        from vllm.distributed import get_pp_group, get_tp_group
        from vllm.logger import init_logger
        pp,tp = get_pp_group(),get_tp_group()
        self.stage,self.pp,self.tp_rank,self.tp = pp.rank_in_group,pp.world_size,tp.rank_in_group,tp.world_size
        self.device,self.config = device,config
        self.diag = None
        if directory := os.environ.get("KIMI_SM80_DIAG_DIR"):
            from vllm.v1.worker.sm80_diagnostics import Diagnostics
            self.diag = Diagnostics(directory, self.stage, self.tp_rank,
                                    os.environ.get("KIMI_SM80_DIAG_KERNELS") == "1")
        self.emit = emit or (lambda x: init_logger(__name__).info(
            "SM80_PP_LAYER_PROFILE %s",json.dumps(x,sort_keys=True)))
        matches = [m for m in model.modules() if type(m).__name__ == "KimiLinearModel"
                   and hasattr(m,"start_layer") and hasattr(m,"end_layer")]
        if len(matches) != 1:
            raise RuntimeError("PP layer profile requires exactly one target KimiLinearModel")
        base = matches[0]
        self.lo,self.hi = base.start_layer,base.end_layer
        if not 0 <= self.lo < self.hi <= 93 or len(base.layers) != 93:
            raise RuntimeError("PP layer profile expects the 93-layer target")
        self.types = {i:type(base.layers[i].self_attn).__name__
                      for i in range(self.lo,self.hi)}
        self.handles = []
        self.component_enabled = config.get("components",False)
        self.mlp_types = {}
        self.indexer_layers = set()
        self.parts = None
        self.step,self.eligible,self.samples = 0,0,0
        self.active = None
        self.residual_blocks = {}
        for i in range(self.lo,self.hi):
            layer = base.layers[i]
            if self.diag is not None and getattr(layer, "use_attn_res", False):
                # Future blocks are uninitialized until their write layer.
                before = layer.prev_valid_blocks
                self.residual_blocks[i] = (before, before+int(layer.is_block_write_layer))
            self.handles.append(layer.register_forward_pre_hook(
                lambda m,args,kwargs,i=i: self._begin_layer(i,args,kwargs),
                with_kwargs=True))
            self.handles.append(base.layers[i].register_forward_hook(
                lambda m,args,out,i=i: self._end_layer(i,out)))
            if self.diag is not None and i == 0:
                for name, module in (
                    ("input_norm", getattr(layer,"input_layernorm",None)),
                    ("attention", layer.self_attn),
                    ("attention_o_proj", getattr(layer.self_attn,"o_proj",None)),
                    ("post_attention_norm", getattr(layer,"post_attention_layernorm",None)),
                    ("mlp", layer.mlp),
                ):
                    if isinstance(module,torch.nn.Module):
                        self._hook_trace(module,i,name)
            if self.component_enabled:
                layer = base.layers[i]
                self.mlp_types[i] = type(layer.mlp).__name__
                self._hook_component(layer.self_attn,i,"attention")
                self._hook_component(layer.mlp,i,"mlp")
                indexer = getattr(layer.self_attn,"dsa_indexer",None)
                if isinstance(indexer,torch.nn.Module):
                    self.indexer_layers.add(i)
                    self._hook_component(indexer,i,"indexer")

    def _hook_trace(self,module,i,name):
        """Extra layer-0 boundaries, separate from timing hooks."""
        self.handles.append(module.register_forward_pre_hook(
            lambda m,args,kwargs,i=i,n=name: self._trace_inputs(i,n,args,kwargs),
            with_kwargs=True))
        self.handles.append(module.register_forward_hook(
            lambda m,args,out,i=i,n=name: self._trace_outputs(i,n,out)))

    def _trace_inputs(self,i,name,args,kwargs):
        if self.active is None or self.diag.layer != i:
            return
        from vllm.v1.worker.sm80_diagnostics import sample
        for j,value in enumerate(args):
            if isinstance(value,torch.Tensor) and value.is_floating_point():
                sample(f"{name}.input{j}",value)
        for key,value in sorted(kwargs.items()):
            if isinstance(value,torch.Tensor) and value.is_floating_point():
                sample(f"{name}.input.{key}",value)

    def _trace_outputs(self,i,name,out):
        if self.active is None or self.diag.layer != i:
            return
        from vllm.v1.worker.sm80_diagnostics import sample
        for j,value in enumerate(out if isinstance(out,(list,tuple)) else (out,)):
            sample(f"{name}.output{j}",value)

    def _hook_component(self,module,i,name):
        self.handles.append(module.register_forward_pre_hook(
            lambda m,args,i=i,name=name: self._begin_component(i,name)))
        self.handles.append(module.register_forward_hook(
            lambda m,args,out,i=i,name=name: self._end_component(i,name)))

    def _begin_component(self,i,name):
        if self.parts is None:
            return
        key = (i,name)
        if i not in self.active or self.active[i][1] is not None or key in self.parts:
            raise RuntimeError("PP component profile unexpected/duplicate call")
        if torch.cuda.current_stream(self.device).cuda_stream != self.stream_id:
            if name != "indexer":
                raise RuntimeError("PP primary component changed stream")
            # A nested indexer may execute on an auxiliary stream. Do not
            # report it as an additive portion of the parent layer.
            self.parts[key] = [None,None]
            return
        self.parts[key] = [self._event(),None]

    def _end_component(self,i,name):
        if self.parts is None:
            return
        pair = self.parts.get((i,name))
        if pair is None:
            raise RuntimeError("PP component profile missing start")
        if pair[0] is None:
            return
        if torch.cuda.current_stream(self.device).cuda_stream != self.stream_id:
            if name == "indexer":
                pair[0] = None
                return
            raise RuntimeError("PP primary component changed stream")
        pair[1] = self._event()

    def _component_record(self,i):
        def duration(name):
            a,b = self.parts.get((i,name),(None,None))
            return a.elapsed_time(b) if a is not None and b is not None else None
        return dict(attention_ms=duration("attention"),mlp_ms=duration("mlp"),
                    mlp_kind=self.mlp_types[i],
                    indexer_expected=i in self.indexer_layers,
                    indexer_ms=duration("indexer"))

    def _event(self):
        current = torch.cuda.current_stream(self.device)
        if current.cuda_stream != self.stream_id:
            raise RuntimeError("PP layer profile model stream changed")
        e = torch.cuda.Event(enable_timing=True)
        e.record(current)
        return e

    def _live_residual(self,i,value,output=False):
        if i not in self.residual_blocks or value is None:
            return value
        count = self.residual_blocks[i][int(output)]
        if not isinstance(value,torch.Tensor) or value.ndim != 3 or not 0 <= count <= value.shape[1]:
            raise RuntimeError("unexpected Attention Residual block buffer shape")
        # Observe only initialized blocks; never overwrite the buffer.
        return value[:, :count, :] if count else None

    def _begin_layer(self,i,args=(),kwargs=None):
        if self.active is not None:
            if i in self.active:
                raise RuntimeError("PP layer profile duplicate layer call")
            self.active[i] = [self._event(),None]
            if self.diag is not None:
                from vllm.v1.worker.sm80_diagnostics import sample
                self.diag.layer = i
                named = dict(zip(("positions","hidden_states","residual","prefix_sum"),args))
                named.update(kwargs or {})
                for name,value in sorted(named.items()):
                    if name == "residual":
                        value = self._live_residual(i,value)
                    if isinstance(value,torch.Tensor) and (value.is_floating_point() or name == "positions"):
                        sample(f"input.{name}",value)

    def _end_layer(self,i,out=None):
        if self.active is not None:
            if i not in self.active or self.active[i][1] is not None:
                raise RuntimeError("PP layer profile missing/duplicate start")
            self.active[i][1] = self._event()
            if self.diag is not None:
                from vllm.v1.worker.sm80_diagnostics import sample
                for j,x in enumerate(out if isinstance(out,(list,tuple)) else (out,)):
                    if j == 2:
                        x = self._live_residual(i,x,output=True)
                    sample(f"output{j}", x)
                self.diag.layer = None

    @contextmanager
    def observe(self, scheduler_output):
        self.step += 1
        shape = scheduled_shape(scheduler_output)
        c = self.config
        if self.diag is not None:
            if not self.diag.select(scheduler_output,shape,c) or torch.cuda.is_current_stream_capturing():
                yield
                return
            with self.diag.capture(shape), self._measure(shape,c):
                yield
            return
        if (shape is None or shape["phase"] != c["phase"]
                or not c["low"] <= shape["context_after"] <= c["high"]
                or self.samples >= c["limit"]):
            yield
            return
        self.eligible += 1
        if (self.eligible-1)%c["every"] or torch.cuda.is_current_stream_capturing():
            yield
            return
        with self._measure(shape,c):
            yield

    @contextmanager
    def _measure(self,shape,c):
        self.stream_id = torch.cuda.current_stream(self.device).cuda_stream
        self.active = {}
        self.parts = {} if self.component_enabled else None
        start = self._event()
        try:
            yield
            end = self._event()
            end.synchronize()
            actual = self.active
            self.samples += 1
            complete = (list(actual) == list(range(self.lo,self.hi))
                        and all(v[1] is not None for v in actual.values()))
            layers = [dict(layer=i,kind=self.types[i],ms=a.elapsed_time(b))
                      for i,(a,b) in actual.items() if b is not None]
            if self.parts is not None:
                for entry in layers:
                    entry["components"] = self._component_record(entry["layer"])
            record = dict(schema=1,label=c["label"],step=self.step,
                           component_profile=self.component_enabled,
                           stage=self.stage,pp=self.pp,tp_rank=self.tp_rank,tp=self.tp,
                           start_layer=self.lo,end_layer=self.hi,complete=complete,
                           stage_span_ms=start.elapsed_time(end),layers=layers,**shape)
            if self.diag is None:
                self.emit(record)
            else:
                record["trace_schema"] = 2
                record["attn_res_live_blocks"] = self.residual_blocks
                self.diag.record = record
            # Specialized decode can bypass module hooks. Explicit incomplete
            # records are not silently turned into per-layer timing estimates.
        finally:
            self.parts = None
            self.active = None

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
