"""Synchronous C1 DSpark verification budget, chosen before seeing next draft."""
from vllm.v1.core.sched.scheduler import Scheduler


class SM80BudgetScheduler(Scheduler):
    allow_sampling = False
    _owner = None
    _budget = 4
    _misses = 0

    def _update_request_with_output(self, request, new_token_ids, is_stale=False):
        n = len(new_token_ids)
        result = super()._update_request_with_output(request, new_token_ids, is_stale)
        if self._owner is not request:
            self._owner = request
            self._budget, self._misses = 4, 0
        if not is_stale and n and not result[1]:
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
