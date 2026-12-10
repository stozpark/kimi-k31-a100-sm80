"""Default-off launch policy for isolated exact scheduling experiments."""


def validate(args, tp, pp):
    if args.kda_state_cache != "stock":
        if not (args.fused_kda_verify and args.spec and args.seqs == 1
                and tp == 8 and pp in (3, 4) and args.text_only
                and args.graph == "decode" and args.fusion_plan is None):
            raise ValueError("KDA state-cache tuning requires C1 TP8 PP3/4 "
                             "text DSpark fused KDA graph, no fusion plan")
    if args.dsa_prep_overlap:
        if not (args.pack_dsa and args.spec and args.seqs == 1
                and tp == 8 and pp in (3, 4) and args.text_only
                and args.graph == "decode" and not args.ep
                and args.tp_indexer_shard == "off"
                and not args.mqa_pair and args.pp_static == "off"):
            raise ValueError("DSA prep overlap requires C1 TP8 PP3/4 "
                             "packed text DSpark graph, stock indexer/PP, no EP/pair")
    if args.dsa_prep_overlap and args.kda_state_cache != "stock":
        raise ValueError("qualify the two scheduling experiments independently")


def apply_env(args, env):
    env["KIMI_SM80_KDA_STATE_CACHE"] = args.kda_state_cache
    env["KIMI_SM80_DSA_PREP_OVERLAP"] = "1" if args.dsa_prep_overlap else "0"
    if args.dsa_prep_overlap or args.kda_state_cache != "stock":
        env["VLLM_ENABLE_STARTUP_PLAN"] = "0"
        env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "1"
