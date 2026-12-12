"""Isolated diagnostic launcher policy, not a serving optimization."""


def validate(a, tp, pp):
    if not a.marlin_trace:
        return
    if not (
        a.nsys_output and a.graph == "eager" and tp == 8 and pp in (3, 4)
        and a.seqs == 1 and a.spec == 4 and a.text_only
        and a.moe == "marlin" and a.marlin_situ_qdq
        and not a.ep and not a.fused_moe and not a.moe_mma
        and not a.fused_kda_verify and a.draft_head == "none"
        and a.pp_static == "off" and a.tp_indexer_shard == "off"
        and not a.mqa_pair and not a.mqa_direct_bf16
        and a.prefill_shard == a.prefill_local_pair == a.prefill_paged_kv == "off"
        and a.kda_prefill_plan == "off"
        and not a.prefill_regression_trace and not a.pp_layer_profile
        and a.prefill_window_profile == "off" and not a.tp_indexer_audit
        and not a.c1_indexer_workspace and not a.memory_report
        and not a.marlin_route_align and not a.marlin_fused_prep
        and a.qdq_input_config == a.qdq_epilogue_config == a.qdq_round == "stock"
        and a.fusion_plan is None and not a.dsa_prep_overlap
        and not a.latent_ar_norm and a.kda_state_cache == "stock"
        and not a.marlin_meta_warp and not a.marlin_scale_reuse
        and not a.marlin_tail_load and not a.marlin_a_row_base and not a.marlin_fp4_codec
        and not a.marlin_direct_reduce and not a.marlin_router_reg
        and a.markov_block == 2048 and a.draft_mode == "probabilistic-block"
        and not a.draft_local_greedy
    ):
        raise ValueError("Marlin trace requires isolated eager C1 TP8 PP3/4 "
                         "Spec4 Marlin-QDQ and --nsys-output")


def apply_env(a, env):
    env["KIMI_SM80_MARLIN_TRACE"] = "1" if a.marlin_trace else "0"
