"""CPU-only C1 request routing. Unknown requests always use stock prefill."""
from contextlib import contextmanager
from contextvars import ContextVar

text_prefill = ContextVar("sm80_text_prefill", default=False)


_counts = ContextVar("sm80_window_counts", default=None)


def count_window(key):
    counts = _counts.get()
    if counts is not None:
        counts[key] += 1


class TextRoute:
    def __init__(self):
        self.text_id = None

    def select(self, step):
        if self.text_id in step.finished_req_ids:
            self.text_id = None
        new = step.scheduled_new_reqs
        ids = step.num_scheduled_tokens
        if new:
            self.text_id = None
            if len(new) == 1:
                req = new[0]
                if (getattr(req, "mm_features", None) == []
                        and getattr(req, "prompt_embeds", None) is None
                        and getattr(req, "prompt_token_ids", None) is not None
                        and getattr(req, "num_computed_tokens", None) == 0):
                    self.text_id = req.req_id
        if getattr(step, "scheduled_encoder_inputs", None) or len(ids) > 1:
            self.text_id = None
        return self.text_id is not None and len(ids) == 1 and self.text_id in ids


@contextmanager
def route_scope(enabled, report=None):
    counts = dict(stock=0, attempted=0, handled=0) if report else None
    scope = _counts.set(counts)
    token = text_prefill.set(enabled)
    try:
        yield
    finally:
        text_prefill.reset(token)
        _counts.reset(scope)
    if counts and any(counts.values()):
        report(enabled, counts)
