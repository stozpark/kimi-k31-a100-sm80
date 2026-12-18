"""CPU-only request routing. Unknown requests always use stock prefill."""
from contextlib import contextmanager
from contextvars import ContextVar

image_prefill = ContextVar("sm80_image_prefill", default=False)
text_prefill = ContextVar("sm80_text_prefill", default=False)


_counts = ContextVar("sm80_window_counts", default=None)


def count_window(key, amount=1):
    counts = _counts.get()
    if counts is not None:
        counts[key] = counts.get(key, 0) + amount


def _track_preemptions(blocked, step):
    # Pinned vLLM can re-send a preempted request as NewRequestData
    # on a later step with zero computed tokens and no resumed_req_ids.
    blocked.difference_update(step.finished_req_ids)
    blocked.update(getattr(step, "preempted_req_ids", None) or ())
    cached = getattr(step, "scheduled_cached_reqs", None)
    blocked.update(getattr(cached, "resumed_req_ids", None) or ())


class BatchRoute:
    """Track admission by ID across reordered and chunked PP scheduler steps."""
    def __init__(self):
        self.blocked = set()
        self.known = {}
        self.image = False

    def select(self, step, allow_images=False):
        active = set(step.num_scheduled_tokens)
        _track_preemptions(self.blocked, step)
        for rid in self.blocked.union(step.finished_req_ids):
            self.known.pop(rid, None)
        self.image = False
        for req in step.scheduled_new_reqs:
            rid = req.req_id
            self.known.pop(rid, None)
            features = getattr(req, "mm_features", None)
            if (rid not in active or rid in self.blocked or not isinstance(features, list)
                    or getattr(req, "num_computed_tokens", None) != 0
                    or getattr(req, "prompt_embeds", None) is not None
                    or getattr(req, "prompt_token_ids", None) is None
                    or any(getattr(f, "modality", None) != "image" for f in features)):
                continue
            self.known[rid] = bool(features)
        if not active or not active.issubset(self.known):
            return False
        enc = getattr(step, "scheduled_encoder_inputs", None)
        if enc and (not isinstance(enc, dict) or
                    any(r not in active or not self.known[r] for r in enc)):
            return False
        self.image = any(self.known[r] for r in active)
        return allow_images or not self.image


class TextRoute:
    def __init__(self):
        self.blocked = set()
        self.text_id = None
        self.image = False

    def select(self, step, allow_images=False):
        _track_preemptions(self.blocked, step)
        if (self.text_id in step.finished_req_ids
                or self.text_id in (getattr(step, "preempted_req_ids", None) or ())):
            self.text_id = None
        new = step.scheduled_new_reqs
        ids = step.num_scheduled_tokens
        if new:
            self.text_id = None
            if len(new) == 1:
                req = new[0]
                features = getattr(req, "mm_features", None)
                self.image = bool(allow_images and isinstance(features, list) and features
                                  and all(getattr(f, "modality", None) == "image" for f in features))
                if ((features == [] or self.image)
                        and getattr(req, "prompt_embeds", None) is None
                        and getattr(req, "prompt_token_ids", None) is not None
                        and getattr(req, "num_computed_tokens", None) == 0):
                    self.text_id = req.req_id
        if self.text_id in self.blocked or (ids and self.text_id not in ids):
            self.text_id = None
        enc = getattr(step, "scheduled_encoder_inputs", None)
        if (len(ids) > 1 or (enc and not (allow_images and self.image
                and isinstance(enc, dict) and set(enc) == {self.text_id}))
                or (self.image and not allow_images)):
            self.text_id = None
        return self.text_id is not None and len(ids) == 1 and self.text_id in ids


@contextmanager
def route_scope(enabled, report=None, *, image=False):
    counts = dict(stock=0, attempted=0, handled=0, paged=0) if report else None
    scope = _counts.set(counts)
    image_token = image_prefill.set(bool(enabled and image))
    token = text_prefill.set(enabled)
    try:
        yield
    finally:
        image_prefill.reset(image_token)
        text_prefill.reset(token)
        _counts.reset(scope)
    if counts and any(counts.values()):
        report(enabled, counts)
