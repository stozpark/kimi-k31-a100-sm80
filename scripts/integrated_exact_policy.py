"""Independent A/B gate for the newly integrated decode candidates.

No runtime code or performance contract is certified by this policy.
Only explicit opt-in experiments enter the checks below.
"""


def validate(a):
    decode = (
        a.kda_state_cache != "stock",
        a.dsa_prep_overlap,
        a.marlin_fused_prep,
        a.latent_ar_norm,
        a.marlin_meta_warp,
        a.marlin_scale_reuse,
        a.marlin_tail_load,
        a.marlin_a_row_base,
        a.marlin_fp4_codec,
        a.marlin_direct_reduce,
        a.marlin_router_reg,
        a.kda_stock_state_cache != "stock",
        a.kda_stock_vtile != "stock",
    )
    if not any(decode):
        return
    if sum(decode) != 1:
        raise ValueError("qualify integrated decode candidates one at a time")
    if (
        a.prefill_shard != "off" or a.prefill_local_pair != "off"
        or a.prefill_paged_kv != "off" or a.kda_prefill_plan != "off"
        or a.c1_indexer_workspace or a.memory_report
        or a.prefill_window_profile != "off" or a.prefill_regression_trace
        or a.pp_layer_profile or a.tp_indexer_audit or a.nsys_output
        or a.tp_indexer_shard != "off" or a.mqa_direct_bf16
        or a.mqa_pair or a.pp_static != "off" or a.fusion_plan is not None
        or a.marlin_trace
    ):
        raise ValueError("qualify integrated decode separately from prefill, "
                         "indexer, PP, profiling and fusion-plan experiments")
    if (
        a.spec != 4 or a.seqs != 1 or a.graph != "decode"
        or not a.text_only or a.ep or a.moe != "marlin"
        or not a.marlin_situ_qdq or a.fused_moe or a.moe_mma
        or a.draft_head != "none"
        or a.qdq_input_config != "stock" or a.qdq_epilogue_config != "stock"
        or a.qdq_round != "stock"
        or a.markov_block != 2048
        or a.draft_mode != "probabilistic-block" or a.draft_local_greedy
    ):
        raise ValueError("integrated decode qualification requires matched "
                         "C1 Spec4 Marlin-QDQ control and stock tuning")
    if a.fused_kda_verify != decode[0]:
        raise ValueError("fused KDA verify is required only for the two-stage state-cache ablation")
    if a.marlin_route_align != decode[2]:
        raise ValueError("active-route align is required only for the Marlin-prep ablation")
