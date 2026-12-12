# SPDX-License-Identifier: Apache-2.0
"""Host-only selection contract for SM80 stock recurrent KDA experiments."""

CACHE_HINTS = {
    "stock": ("", ""),
    "stream-store": ("", ".cs"),
    "stream-rw": (".cg", ".cs"),
}


def eligible(*, sm80, batch_invariant, fused_verify, fusion_plan,
             n, t, width, h, k, v, fp32_state, bf16_qkvo,
             gate_math, metadata_ok, same_device):
    return (sm80 and not batch_invariant and not fused_verify and not fusion_plan
            and n == 1 and 1 <= t <= 5 and width == 5
            and h in (6, 12, 24, 48, 96) and k == v == 128
            and fp32_state and bf16_qkvo and gate_math
            and metadata_ok and same_device)


def resolve(mode, supported, *, explicit=False):
    """Explicit nonstock requests fail closed; serving may use stock fallback."""
    if mode not in CACHE_HINTS:
        raise ValueError("invalid KIMI_SM80_KDA_STOCK_STATE_CACHE")
    if mode != "stock" and not supported:
        if explicit:
            raise ValueError("explicit stock KDA cache experiment requires eligible SM80 Spec4")
        return CACHE_HINTS["stock"]
    return CACHE_HINTS[mode]


VTILE_MODES = {"stock": None, "8": 8, "16": 16}


def resolve_vtile(mode, supported, *, heads, stock_bv, explicit=False):
    """Only change V partition on C1 D=128 stock BV4; keep at least 96 CTAs.

    The grid floor is a conservative screening heuristic, not a latency
    prediction. Unsupported serving shapes retain stock geometry; an
    explicitly requested component experiment must not silently fall back.
    """
    if mode not in VTILE_MODES:
        raise ValueError("invalid KIMI_SM80_KDA_STOCK_VTILE")
    tile = VTILE_MODES[mode]
    if tile is None:
        return None
    if supported and stock_bv == 4 and heads in (6, 12, 24, 48):
        if heads * (128 // tile) >= 96:
            return tile
    if explicit:
        raise ValueError("explicit stock KDA V-tile requires eligible SM80 Spec4 BV4 geometry")
    return None
