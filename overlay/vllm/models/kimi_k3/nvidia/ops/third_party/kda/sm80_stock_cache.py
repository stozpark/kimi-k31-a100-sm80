# SPDX-License-Identifier: Apache-2.0
"""Host-only selection contract for SM80 stock recurrent KDA cache hints."""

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
