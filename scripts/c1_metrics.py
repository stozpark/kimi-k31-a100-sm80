"""Parse pinned vLLM speculative counters, including per-position survival."""
import math
import re

NAMES = ("num_drafts", "num_draft_tokens", "num_accepted_tokens", "num_verified_tokens")
POSITION_NAMES = ("num_accepted_tokens_per_pos", "num_verified_tokens_per_pos")
LINE = re.compile(r'^vllm:spec_decode_([a-z_]+)_total(?:\{([^\n]*)\})?[ \t]+([^\s]+)(?:[ \t]+[^\n]*)?$', re.M)
POS = re.compile(r'(?:^|,)\s*position="(\d+)"(?:,|$)')


def parse_metrics(body):
    result = {}
    for name, labels, value in LINE.findall(body):
        if name in POSITION_NAMES:
            match = POS.search(labels)
            if match is None:
                raise ValueError("position counter has no position label")
            name += "_" + str(int(match.group(1)))
        elif name not in NAMES:
            continue
        count = float(value)
        if not math.isfinite(count) or count < 0:
            raise ValueError("invalid speculative counter")
        result[name] = result.get(name, 0.) + count
    return result


def position_profile(delta):
    """Return unconditional survival, conditional acceptance and verify cost.

    No acceptance is inferred from missing positions or median ITL.
    """
    def positions(prefix):
        return {int(key[len(prefix)+1:]): val for key,val in delta.items()
                if key.startswith(prefix+"_")}
    accepted = positions(POSITION_NAMES[0])
    verified = positions(POSITION_NAMES[1])
    n = delta.get("num_drafts",0.)
    if not accepted or not verified or not n:
        return None
    if set(accepted) != set(verified) or set(accepted) != set(range(len(accepted))):
        raise ValueError("incomplete per-position counter coverage")
    if not math.isclose(sum(accepted.values()), delta["num_accepted_tokens"], abs_tol=.01):
        raise ValueError("accepted position counters do not match total")
    if "num_verified_tokens" not in delta or not math.isclose(sum(verified.values()),delta["num_verified_tokens"],abs_tol=.01):
        raise ValueError("verified position counters do not match total")
    prev = n
    rows = []
    for i in range(len(accepted)):
        a,v = accepted[i],verified[i]
        if not 0 <= a <= min(prev,v) or not 0 <= v <= n:
            raise ValueError("inconsistent speculative position counters")
        rows.append(dict(position=i+1,accepted=a,verified=v,
                         survival=a/n,conditional=a/prev if prev else None,
                         verified_fraction=v/n))
        prev=a
    return rows
