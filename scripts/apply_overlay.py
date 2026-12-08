#!/usr/bin/env python3
"""Apply exact source-pinned overlay to a pristine vLLM checkout, never silently rebase."""
import argparse, hashlib, json, pathlib, subprocess, sys

ROOT=pathlib.Path(__file__).resolve().parents[1]
def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout",type=pathlib.Path)
    p.add_argument("--apply",action="store_true")
    a=p.parse_args()
    overlay=ROOT/"overlay"
    manifest=json.loads((overlay/"manifest.json").read_text())
    head=subprocess.check_output(["git","-C",str(a.checkout),"rev-parse","HEAD"],text=True).strip()
    if head!=manifest["upstream_commit"]:
        p.error(f"Expected {manifest['upstream_commit']}, got {head}; do not apply to a different build")
    staged=[]
    for f in manifest["files"]:
        rel=pathlib.PurePosixPath(f["path"])
        if rel.is_absolute() or ".." in rel.parts:
            p.error("invalid overlay path")
        dest=a.checkout/rel
        base=f["base_blob"]
        actual=git_blob(dest.read_bytes()) if dest.is_file() else None
        payload=(overlay/rel).read_bytes()
        if actual!=base:
            p.error(f"base blob mismatch {rel}: {actual} != {base}")
        # Syntax check every changed Python file before writing anything.
        if rel.suffix == ".py":
            compile(payload,str(rel),"exec")
        staged.append((dest,payload))
    if a.apply:
        for dest,payload in staged:
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(payload)
        subprocess.run(["git","-C",str(a.checkout),"diff","--check"],check=True)
    print(f"{'Applied' if a.apply else 'Validated'} {len(staged)} source files")
if __name__=="__main__": run()
