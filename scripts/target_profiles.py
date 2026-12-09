#!/usr/bin/env python3
"""Low-latency launch profiles, with the previous working configuration preserved."""
import argparse
import json
import sys
from pathlib import Path

import launch

PROFILES={
    "baseline": ["--graph","eager"],
    "graph": ["--graph","decode"],
    "native-kda": ["--graph","decode","--native-kda"],
    "packed-dsa": ["--graph","decode","--pack-dsa"],
    "native-packed": ["--graph","decode","--native-kda","--pack-dsa"],
    "spec1": ["--graph","decode","--spec","1","--experimental-spec-pp"],
    "spec2": ["--graph","decode","--spec","2","--experimental-spec-pp"],
    "spec6": ["--graph","decode","--spec","6","--experimental-spec-pp"],
    "spec2-c1-vector": ["--graph","decode","--spec","2","--experimental-spec-pp","--pack-dsa","--fused-moe"],
    "spec4-local-greedy": ["--graph","decode","--spec","4","--experimental-spec-pp","--text-only","--pack-dsa","--fused-moe","--fused-kda-verify","--draft-mode","greedy-standard","--draft-local-greedy"],
    "spec4-greedy-control": ["--graph","decode","--spec","4","--experimental-spec-pp","--text-only","--pack-dsa","--fused-moe","--fused-kda-verify","--draft-mode","greedy-standard"],
    "spec3": ["--graph","decode","--spec","3","--experimental-spec-pp"],
    "spec4": ["--graph","decode","--spec","4","--experimental-spec-pp"],
    "spec5": ["--graph","decode","--spec","5","--experimental-spec-pp"],
    "spec7": ["--graph","decode","--spec","7","--experimental-spec-pp"],
    "spec4-packed": ["--graph","decode","--spec","4","--experimental-spec-pp","--pack-dsa"],
    "spec4-fused": ["--graph","decode","--spec","4","--experimental-spec-pp","--pack-dsa","--fused-markov"],
    "graph-fused-moe": ["--graph","decode","--fused-moe"],
    "spec4-marlin-qdq": ["--graph","decode","--spec","4","--experimental-spec-pp","--pack-dsa","--fused-markov","--marlin-situ-qdq"],
    "spec4-marlin-qdq-kda": ["--graph","decode","--spec","4","--experimental-spec-pp","--pack-dsa","--fused-markov","--marlin-situ-qdq","--fused-kda-verify"],
    "spec4-marlin-qdq-lowm": ["--graph","decode","--spec","4","--experimental-spec-pp","--pack-dsa","--fused-markov","--marlin-situ-qdq","--qdq-input-config","1,128,1","--qdq-epilogue-config","128,1"],
    "spec4-marlin-qdq-greedy": ["--graph","decode","--spec","4","--experimental-spec-pp","--pack-dsa","--marlin-situ-qdq","--draft-mode","greedy-standard"],
    "spec4-marlin-qdq-w8a16": ["--graph","decode","--spec","4","--experimental-spec-pp","--pack-dsa","--fused-markov","--marlin-situ-qdq","--draft-head","fp8"],
    "spec4-fused-moe": ["--graph","decode","--spec","4","--experimental-spec-pp","--pack-dsa","--fused-markov","--fused-moe"],
    "spec4-fused-kda": ["--graph","decode","--spec","4","--experimental-spec-pp","--pack-dsa","--fused-markov","--fused-kda-verify"],
    "spec4-dual-fusion": ["--graph","decode","--spec","4","--experimental-spec-pp","--pack-dsa","--fused-markov","--fused-moe","--fused-kda-verify"],
    "graph-mma-moe": ["--graph","decode","--moe-mma"],
    "spec4-mma-moe": ["--graph","decode","--spec","4","--experimental-spec-pp","--pack-dsa","--fused-markov","--moe-mma","--fused-kda-verify"],
    "spec7-mma-moe": ["--graph","decode","--spec","7","--experimental-spec-pp","--pack-dsa","--fused-markov","--moe-mma","--fused-kda-verify"],
    "spec7-dual-fusion": ["--graph","decode","--spec","7","--experimental-spec-pp","--pack-dsa","--fused-markov","--fused-moe","--fused-kda-verify"],
    "spec4-fused-w8a16": ["--graph","decode","--spec","4","--experimental-spec-pp","--pack-dsa","--fused-markov","--draft-head","fp8"],
    "spec7-fused": ["--graph","decode","--spec","7","--experimental-spec-pp","--pack-dsa","--fused-markov"],
    "spec4-ep": ["--graph","decode","--spec","4","--experimental-spec-pp","--ep"],
    "spec4-fused-ep": ["--graph","decode","--spec","4","--experimental-spec-pp","--ep","--pack-dsa","--fused-markov"],
}
# Same measured MoE path across the width sweep; no custom vector/MMA MoE.
for width in (1,2,3,5,6,7):
    PROFILES[f"spec{width}-marlin-qdq"] = [
        *PROFILES["spec4-marlin-qdq"][:3], str(width),
        *PROFILES["spec4-marlin-qdq"][4:],
    ]
# The profile is a hypothesis, never a synthetic acceptance or guaranteed winner.
DEFAULT="spec4-marlin-qdq"

def profile_args(name,seqs):
    args=PROFILES[name]
    if name=="baseline":
        return list(args)
    return ["--seqs",str(seqs),*args]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list",action="store_true")
    p.add_argument("--profile",choices=PROFILES,default=DEFAULT)
    p.add_argument("--seqs",type=int,default=1,help="C1 defaults to one sequence")
    p.add_argument("launch_args",nargs=argparse.REMAINDER,help="pass launcher arguments after --")
    a=p.parse_args()
    if a.list:
        print(json.dumps(PROFILES,indent=2))
        return
    if a.seqs<1:
        p.error("seqs must be positive")
    rest=a.launch_args[1:] if a.launch_args[:1]==["--"] else a.launch_args
    if not rest:
        p.error("pass launcher arguments after --")
    # Profile arguments are appended last so they take precedence.
    sys.argv=[str(Path(__file__).with_name("launch.py")),*rest,*profile_args(a.profile,a.seqs)]
    launch.main()

if __name__=="__main__":
    main()
