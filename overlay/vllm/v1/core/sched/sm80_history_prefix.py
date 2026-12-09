# SPDX-License-Identifier: Apache-2.0
"""History-only speculative prefix selection. Never inspect current draft values."""
import math


def parse_costs(raw, width):
    costs = tuple(float(x) for x in raw.split(","))
    if len(costs) != width or any(not math.isfinite(x) or x <= 0 for x in costs):
        raise ValueError("provide measured positive cycle ms for widths 1..max_width")
    if any(b < a for a,b in zip(costs,costs[1:])):
        raise ValueError("cycle cost curve must be nondecreasing")
    return costs


class PrefixPolicy:
    def __init__(self, costs, probe_every=8):
        self.costs = tuple(costs)
        if not self.costs or len(self.costs)>7:
            raise ValueError("invalid width range")
        if not all(math.isfinite(x) and x>0 for x in self.costs):
            raise ValueError("invalid cycle costs")
        if any(b<a for a,b in zip(self.costs,self.costs[1:])):
            raise ValueError("cycle costs must be nondecreasing")
        if probe_every<2:
            raise ValueError("probe interval must be >=2")
        self.width = len(costs)
        self.probe_every = probe_every
        self.trials = [0]*self.width
        self.success = [0]*self.width
        self.observations = 0
        self.selections = 0

    def observe(self, verified, accepted):
        # Right-censored survival: observe position i only if it was verified
        # and all earlier draft tokens were accepted.
        if not 0 <= accepted <= verified <= self.width or verified == 0:
            return False
        for i in range(min(verified, accepted+1)):
            self.trials[i] += 1
            self.success[i] += int(i < accepted)
        self.observations += 1
        return True

    def choose(self, capacity):
        if not 1 <= capacity <= self.width:
            raise ValueError("invalid proposal capacity")
        self.selections += 1
        if self.observations < 4 or self.selections % self.probe_every == 0:
            return capacity
        survival, emitted = 1., 1.
        scores = []
        for i in range(capacity):
            survival *= (self.success[i]+1)/(self.trials[i]+2)
            emitted += survival
            scores.append(emitted/self.costs[i])
        return 1+max(range(capacity), key=lambda i:scores[i])


def eligible(request):
    return (not request.is_prefill_chunk
            and not request.use_structured_output
            and not request.has_encoder_inputs
            and request.num_output_placeholders == 0
            and request.num_output_placeholder_steps == 0
            and request.num_computed_tokens == request.num_tokens - 1
            and bool(request.spec_token_ids))
