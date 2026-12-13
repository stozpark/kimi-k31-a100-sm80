#!/usr/bin/env python3
"""CPU-only syntax, manifest and harness check. Does not compile CUDA/Triton."""
import argparse
import ast
import importlib.util
from pathlib import Path
import subprocess
import sys

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torch-contracts",action="store_true",
                        help="require the PyTorch-dependent exact indexer contract tests")
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    count=0
    for name in ("scripts","tests","overlay"):
        for path in sorted((root/name).rglob("*.py")):
            ast.parse(path.read_bytes(),filename=str(path))
            count+=1
    for path in sorted((root/"scripts").glob("*.sh")):
        subprocess.run(["bash","-n",str(path)],check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_harness.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_pp_layout_cpu.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_pp_transport_evidence.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_mma_contract.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_c1_metrics.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_c1_evidence.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_decode_trace.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_capture_decode.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_prefill_window_budget.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_marlin_qdq_contract.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_exact_decode_policy.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_sm80_marlin_prep_contract.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_latent_ar_contract.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_integrated_exact.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_sm80_marlin_trace.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_sm80_marlin_meta_warp.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_sm80_marlin_scale_reuse.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_sm80_marlin_tail_load.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_sm80_mqa_direct_codec.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_sm80_compact_certificate.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_sm80_kda_stock_cache.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_sm80_kda_stock_vtile.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_sm80_marlin_a_row_base.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_sm80_marlin_fp4_codec.py","-v"],cwd=root,check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_sm80_marlin_register_transfers.py","-v"],cwd=root,check=True)
    if importlib.util.find_spec("torch") is not None or args.torch_contracts:
        subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_sm80_prefill_zero_start.py","-v"],cwd=root,check=True)
        subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_sm80_prefill_local_pair.py","-v"],cwd=root,check=True)
        subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_tp_indexer_contract.py","-v"],cwd=root,check=True)
        subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-p","test_sm80_context_merge*.py","-v"],cwd=root,check=True)
    else:
        print("SKIPPED PyTorch exact indexer contracts (torch not installed); run --torch-contracts in the runtime.")
    print(f"Host checks passed ({count} Python files). CUDA build/runtime still unverified.")

if __name__=="__main__":
    main()
