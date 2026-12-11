# SPDX-License-Identifier: Apache-2.0
"""Debug-only eager Kimi layer timing; no scheduling or arithmetic changes."""
import json
from contextlib import contextmanager

import torch


def parse_config(raw):
    if raw == "off":
        return None
    x = json.loads(raw)
    if (set(x) != {"label","phase","every","limit","low","high"}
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
        self.step,self.eligible,self.samples = 0,0,0
        self.active = None
        for i in range(self.lo,self.hi):
            self.handles.append(base.layers[i].register_forward_pre_hook(
                lambda m,args,i=i: self._begin_layer(i)))
            self.handles.append(base.layers[i].register_forward_hook(
                lambda m,args,out,i=i: self._end_layer(i)))

    def _event(self):
        current = torch.cuda.current_stream(self.device)
        if current.cuda_stream != self.stream_id:
            raise RuntimeError("PP layer profile model stream changed")
        e = torch.cuda.Event(enable_timing=True)
        e.record(current)
        return e

    def _begin_layer(self,i):
        if self.active is not None:
            if i in self.active:
                raise RuntimeError("PP layer profile duplicate layer call")
            self.active[i] = [self._event(),None]

    def _end_layer(self,i):
        if self.active is not None:
            if i not in self.active or self.active[i][1] is not None:
                raise RuntimeError("PP layer profile missing/duplicate start")
            self.active[i][1] = self._event()

    @contextmanager
    def observe(self, scheduler_output):
        self.step += 1
        shape = scheduled_shape(scheduler_output)
        c = self.config
        if (shape is None or shape["phase"] != c["phase"]
                or not c["low"] <= shape["context_after"] <= c["high"]
                or self.samples >= c["limit"]):
            yield
            return
        self.eligible += 1
        if (self.eligible-1)%c["every"] or torch.cuda.is_current_stream_capturing():
            yield
            return
        self.stream_id = torch.cuda.current_stream(self.device).cuda_stream
        self.active = {}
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
            self.emit(dict(schema=1,label=c["label"],step=self.step,
                           stage=self.stage,pp=self.pp,tp_rank=self.tp_rank,tp=self.tp,
                           start_layer=self.lo,end_layer=self.hi,complete=complete,
                           stage_span_ms=start.elapsed_time(end),layers=layers,**shape))
            # Specialized decode can bypass module hooks. Explicit incomplete
            # records are not silently turned into per-layer timing estimates.
        finally:
            self.active = None

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
