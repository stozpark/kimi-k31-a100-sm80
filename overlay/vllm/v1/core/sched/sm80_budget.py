"""Synchronous C1 DSpark verification budget, chosen before seeing next draft."""
import logging

from vllm.v1.core.sched.scheduler import Scheduler

_log = logging.getLogger(__name__)


class SM80BudgetScheduler(Scheduler):
    allow_sampling = False
    _owner = None
    _budget = 4
    _misses = 0
    _seen_widths = 0
    _dropped = 0

    @staticmethod
    def _ready(req):
        # A synchronous decode must consume the last real token before
        # verifying the first proposal. PP can still have work in flight.
        return (req.num_in_flight_tokens == 0 and req.num_output_placeholders == 0
                and req.num_tokens - req.num_computed_tokens == 1)

    def _needs_no_more_steps(self, request):
        # Synchronous PP may have computed speculative positions whose
        # acceptance has not returned yet. Do not schedule a negative query
        # or a second verification until the real-token frontier advances.
        if (request.num_in_flight_tokens and
                request.num_computed_tokens >= request.num_tokens + request.num_output_placeholders):
            return True
        return super()._needs_no_more_steps(request)

    def schedule(self, throttle_prefills=False):
        # Drop stale proposals BEFORE allocating slots, never shrink an
        # already dispatched query or change accepted-token accounting.
        for req in self.running:
            if req.spec_token_ids and not self._ready(req):
                self._dropped += 1
                if self._dropped & (self._dropped - 1) == 0:
                    _log.warning("SM80 draft drops=%d pending=%d inflight=%d placeholders=%d",
                                 self._dropped, req.num_tokens - req.num_computed_tokens,
                                 req.num_in_flight_tokens, req.num_output_placeholders)
                req.spec_token_ids = []
        return super().schedule(throttle_prefills=throttle_prefills)

    def _update_after_schedule(self, scheduler_output):
        # Freeze this step independently of future draft/grammar updates.
        drafts = scheduler_output.scheduled_spec_decode_tokens
        for rid, ids in drafts.items():
            scheduled = scheduler_output.num_scheduled_tokens.get(rid, 0)
            if scheduled < len(ids) + self.num_sampled_tokens_per_step:
                raise RuntimeError(
                    f"SM80 invalid verification step: scheduled={scheduled} "
                    f"drafts={len(ids)} bonus={self.num_sampled_tokens_per_step}")
            drafts[rid] = list(ids)
            if not self._seen_widths & (1 << len(ids)):
                self._seen_widths |= 1 << len(ids)
                _log.info("SM80 verification scheduled=%d drafts=%d bonus=%d budget=%d",
                          scheduled, len(ids), self.num_sampled_tokens_per_step, self._budget)
        return super()._update_after_schedule(scheduler_output)

    _verified_request = None

    def update_from_output(self, scheduler_output, model_runner_output):
        # PP outputs can arrive after a different step was scheduled.
        # Read the completed step, never a global last-scheduled width.
        drafts = scheduler_output.scheduled_spec_decode_tokens
        self._verified_request = None
        if len(drafts) == 1:
            rid, ids = next(iter(drafts.items()))
            counts = getattr(model_runner_output, "num_verified_tokens_per_req", None)
            if counts is not None:
                verified = any(req_id == rid and n > 0 for req_id, n in
                               zip(model_runner_output.req_ids, counts, strict=True))
            else:
                verified = bool(ids) and ids[0] >= 0
            if ids and verified:
                self._verified_request = self.requests.get(rid)
        try:
            return super().update_from_output(scheduler_output, model_runner_output)
        finally:
            self._verified_request = None

    def _update_request_with_output(self, request, new_token_ids, is_stale=False):
        n = len(new_token_ids)
        result = super()._update_request_with_output(request, new_token_ids, is_stale)
        if is_stale:
            return result
        if self._owner is not request:
            self._owner = request
            self._budget, self._misses = 4, 0
        if request is self._verified_request and n and not result[1]:
            self._misses = self._misses + 1 if n == 1 else 0
            if self._misses >= 3:
                self._budget = 2
            elif n >= 3:
                self._budget = 4
        if result[1]:
            self._owner = None
        return result

    def update_draft_token_ids(self, draft_token_ids):
        super().update_draft_token_ids(draft_token_ids)
        for rid in draft_token_ids.req_ids:
            req = self.requests.get(rid)
            if (req is not None and req is self._owner and not req.is_prefill_chunk
                    and not req.is_finished() and req.sampling_params is not None
                    and (self.allow_sampling or req.sampling_params.temperature == 0)
                    and self._budget == 2
                    and len(req.spec_token_ids) == 4):
                req.spec_token_ids = req.spec_token_ids[:2]


class ProbabilisticBudgetScheduler(SM80BudgetScheduler):
    """Standard rejection only. Never inspect proposed values to pick the budget."""
    allow_sampling = True
