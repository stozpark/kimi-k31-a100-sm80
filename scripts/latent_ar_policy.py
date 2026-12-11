"""Default-off, one-factor exact latent AR/RMSNorm experiment."""
def validate(args, tp, pp):
    if not args.latent_ar_norm:
        return
    if not (
        tp == 8 and pp in (3, 4) and args.tp_ar == "custom"
        and args.ar_algo == "1stage"
        and args.seqs == 1 and args.text_only and args.spec
        and args.graph == "decode" and not args.ep
        and args.pp_static == "off" and args.tp_indexer_shard == "off"
        and not args.dsa_prep_overlap and args.kda_state_cache == "stock"
        and not args.marlin_fused_prep and not args.marlin_route_align
        and args.fusion_plan is None and not args.fused_moe and not args.moe_mma
        and args.qdq_input_config == args.qdq_epilogue_config == args.qdq_round == "stock"
    ):
        raise ValueError(
            "latent AR norm requires C1 TP8 PP3/4 text DSpark decode, "
            "custom 1stage AR, stock scheduling and no EP or competing experiment"
        )


def apply_env(args, env):
    env["KIMI_SM80_LATENT_AR_NORM"] = "1" if args.latent_ar_norm else "0"
    if args.latent_ar_norm:
        env["VLLM_ENABLE_STARTUP_PLAN"] = "0"
        env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "1"
