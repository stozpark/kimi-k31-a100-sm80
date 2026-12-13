#!/usr/bin/env python3
"""Read-only Nsight SQLite decode diagnostics; no cross-node clock assumption."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

KERNEL = 'CUPTI_ACTIVITY_KIND_KERNEL'
COPIES = {'CUPTI_ACTIVITY_KIND_MEMCPY': 'memcpy', 'CUPTI_ACTIVITY_KIND_MEMSET': 'memset'}
PHASE = re.compile(r'^execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)$')
DETAIL = re.compile(r'^execute_\d+_context_(\d+)\(sq(\d+)sk\d+sqsq\d+sqsk\d+\)_generation_(\d+)\(sq(\d+)sk\d+sqsq\d+sqsk\d+\)$')
# Deliberately narrow, source-backed name hints, not a call-stack analysis.
RULES = (
    ('nccl_p2p', r'nccl.*send_?recv'),
    ('nccl_allreduce', r'nccl.*all_?reduce'),
    ('nccl_other', r'nccl'),
    ('custom_ar', r'cross_device_reduce_[12]stage|sm80_tp8_reduce_rmsnorm'),
    ('moe_marlin', r'marlin_moe_wna16::marlin\b'),
    ('dense_marlin', r'\bmarlin::marlin\b'),
    ('dsa_score', r'_fp8_(?:paged_)?mqa_logits_kernel|_sm80_paged_mqa_pair_kernel'),
    ('dsa_topk_hint', r'topkperrow(?:decode|prefill)|persistent_topk|cooperative_topk'),
    ('kda_recurrence', r'fused_recurrent_kda|_kda_gate_beta_fwd_kernel'),
    ('draft_markov', r'_markov_(?:sample|select)_kernel'),
)


def category(name):
    return next((label for label, pattern in RULES if re.search(pattern, name, re.I)), 'unclassified')


def connect(path):
    p = Path(path).resolve(strict=True)
    if not p.is_file():
        raise ValueError('SQLite input must be a file')
    db = sqlite3.connect(p.as_uri() + '?mode=ro', uri=True)
    db.execute('PRAGMA query_only=ON')
    return db


def tables(db):
    return {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def require(db, table, fields):
    actual = {r[1] for r in db.execute(f'PRAGMA table_info("{table}")')}
    if not set(fields) <= actual:
        raise ValueError(f'{table}: missing columns {sorted(set(fields)-actual)}; unsupported export')
    return actual


def phases(db):
    require(db, 'StringIds', ('id', 'value'))
    require(db, 'NVTX_EVENTS', ('start', 'end', 'globalTid', 'text', 'textId'))
    sql = '''SELECT n.start,n.end,n.globalTid,COALESCE(n.text,s.value)
             FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id
             WHERE n.end IS NOT NULL AND n.globalTid IS NOT NULL'''
    for start, end, tid, label in db.execute(sql):
        if not isinstance(label, str) or not label.startswith('execute_'):
            continue
        match = PHASE.fullmatch(label) or DETAIL.fullmatch(label)
        if match is None:
            # Unknown iteration annotation cannot be silently treated as decode.
            kind = 'unknown'
        else:
            c, ct, g, gt = map(int, match.groups())
            kind = 'c1_decode' if c == ct == 0 and g == 1 and gt > 0 else 'other'
        if not all(type(x) is int for x in (start, end, tid)) or end <= start:
            raise ValueError('invalid NVTX iteration interval')
        yield (start, end, tid & ~0xffffff, kind, label)


def activities(db, bounds=None):
    ts = tables(db)
    require(db, KERNEL, ('start', 'end', 'deviceId', 'globalPid', 'demangledName'))
    require(db, 'StringIds', ('id', 'value'))
    # Only named tables and bound integer parameters, no SQL from the manifest.
    where = '' if bounds is None else ' WHERE a.end > ? AND a.start < ?'
    params = () if bounds is None else bounds
    sql = f'''SELECT a.start,a.end,a.deviceId,a.globalPid,s.value FROM {KERNEL} a
              LEFT JOIN StringIds s ON a.demangledName=s.id''' + where
    for start, end, device, pid, name in db.execute(sql, params):
        if not isinstance(name, str) or not name:
            raise ValueError('unresolved kernel name')
        yield start, end, device, pid, category(name), name
    for table, label in COPIES.items():
        if table not in ts:
            continue  # Nsight can omit empty activity tables.
        require(db, table, ('start', 'end', 'deviceId', 'globalPid'))
        sql = f'SELECT a.start,a.end,a.deviceId,a.globalPid FROM {table} a' + where
        for start, end, device, pid in db.execute(sql, params):
            yield start, end, device, pid, label, table


def checked(row):
    start, end, device, pid, label, name = row
    if not all(type(x) is int for x in (start, end, device, pid)) or start < 0 or end <= start or min(device,pid) < 0:
        raise ValueError('invalid GPU activity interval or identifier')
    return row


def sweep(events, start, end):
    """Partition captured interval by active category set, not sum of kernels."""
    if not all(type(x) is int for x in (start,end)) or not 0 <= start < end:
        raise ValueError('invalid analysis window')
    edges = defaultdict(Counter)
    counts, work = Counter(), Counter()
    raw = defaultdict(lambda: [0,0])
    clipped = 0
    for a,b,_,_,label,name in events:
        if b <= start or a >= end:
            continue
        clipped += int(a < start or b > end)
        a,b = max(a,start),min(b,end)
        edges[a][label] += 1
        edges[b][label] -= 1
        counts[label] += 1
        work[label] += b-a
        raw[name][0] += 1
        raw[name][1] += b-a
    edges[start]; edges[end]
    active = Counter()
    union, exclusive = Counter(), Counter()
    idle = overlap = same_category_parallel = busy = 0
    prev = start
    for t, changes in sorted(edges.items()):
        dt = t-prev
        labels = [k for k,v in active.items() if v]
        if labels:
            busy += dt
            for label in labels: union[label] += dt
            if len(labels)==1: exclusive[labels[0]] += dt
            else: overlap += dt
            if sum(active.values()) > 1 and len(labels)==1:
                same_category_parallel += dt
        else:
            idle += dt
        active.update(changes)
        if any(v < 0 for v in active.values()):
            raise ValueError('invalid event edges')
        prev = t
    if any(active.values()) or busy+idle != end-start or sum(exclusive.values())+overlap != busy:
        raise RuntimeError('interval conservation failure')
    def ms(ns): return ns/1e6
    return dict(window_ms=ms(end-start), captured_busy_ms=ms(busy), no_captured_activity_ms=ms(idle),
                cross_category_overlap_ms=ms(overlap), same_category_parallel_ms=ms(same_category_parallel),
                boundary_clipped_events=clipped, categories={k:dict(events=counts[k],
                    summed_ms=ms(work[k]), union_ms=ms(union[k]), exclusive_ms=ms(exclusive[k]))
                    for k in sorted(counts)},
                kernel_names=[dict(name=k,events=v[0],summed_ms=ms(v[1]))
                    for k,v in sorted(raw.items(),key=lambda kv:(-kv[1][1],kv[0]))])


def inspect(path):
    with closing(connect(path)) as db:
        lanes = defaultdict(lambda: [None,None,0])
        for start,end,device,pid,_,_ in map(checked, activities(db)):
            r=lanes[(device,pid)]
            r[0]=start if r[0] is None else min(r[0],start)
            r[1]=end if r[1] is None else max(r[1],end)
            r[2]+=1
        marks=list(phases(db))
        return dict(path=str(path), lanes=[dict(device=d,global_pid=p,first_ns=r[0],last_ns=r[1],events=r[2])
                   for (d,p),r in sorted(lanes.items())],
                   iterations=[dict(start_ns=a,end_ns=b,global_pid=p,phase=k,label=s)
                   for a,b,p,k,s in sorted(marks)], present_copy_tables=sorted(tables(db)&COPIES.keys()))


def report_node(path, start, end, tp):
    if not all(type(x) is int for x in (start,end)) or not 0 <= start < end:
        raise ValueError('invalid analysis window')
    with closing(connect(path)) as db:
        lanes=defaultdict(list)
        for row in map(checked,activities(db,(start,end))):
            lanes[(row[2],row[3])].append(row)
        if len(lanes)!=tp or len({d for d,p in lanes})!=tp or len({p for d,p in lanes})!=tp:
            raise ValueError('expected exactly one worker per GPU and all TP lanes in window')
        # CPU NVTX is a phase sanity check, NOT GPU step-boundary attribution.
        marks=defaultdict(list)
        for a,b,p,k,s in phases(db):
            if a < end and b > start:
                marks[p].append((a,b,k,s))
        result=[]
        for (d,p), rows in sorted(lanes.items()):
            lane_marks=marks[p]
            if not lane_marks or any(k!='c1_decode' for _,_,k,_ in lane_marks):
                raise ValueError(f'GPU {d}: missing pure C1 decode phase evidence or mixed phase')
            complete=sum(start<=a and b<=end for a,b,_,_ in lane_marks)
            if complete < 2:
                raise ValueError(f'GPU {d}: fewer than two complete decode enqueue ranges')
            if not any(row[4] not in ('memcpy','memset') for row in rows):
                raise ValueError(f'GPU {d}: missing kernel activity')
            result.append(dict(device=d,global_pid=p,complete_decode_enqueue_ranges=complete,
                               **sweep(rows,start,end)))
        return dict(start_ns=start,end_ns=end,lanes=result,
                    present_copy_tables=sorted(tables(db)&COPIES.keys()))


def report(manifest, directory):
    tp,pp=manifest.get('tp'),manifest.get('pp')
    nodes=manifest.get('nodes')
    if tp!=8 or pp not in (3,4) or not isinstance(nodes,list) or len(nodes)!=pp:
        raise ValueError('require TP8 PP3/4 and every node export')
    ids=[x['node'] for x in nodes]
    if any(type(x) is not int for x in ids) or set(ids)!=set(range(pp)):
        raise ValueError('missing or duplicate node')
    paths=[(directory/x['sqlite']).resolve(strict=True) for x in nodes]
    if len(set(paths))!=pp:
        raise ValueError('duplicate SQLite export')
    reports=[]
    for node,path in sorted(zip(nodes,paths),key=lambda pair:pair[0]['node']):
        reports.append(dict(node=node['node'],sqlite=str(path),
                            **report_node(path,node['start_ns'],node['end_ns'],tp)))
    return dict(status='DIAGNOSTIC_ONLY',tp=tp,pp=pp,nodes=reports,
        warning='Node clocks and selected local intervals are not synchronized. GPU category unions may overlap; no captured activity is not proved hardware idle. NVTX enqueue ranges do not establish GPU completion or exact cycle count. Kernel name hints do not assign W13/W2 or target/draft ownership. Do not sum across devices/nodes, infer PP/TP rank from device ID, or convert category times to TPOT without causal trace evidence.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    i=sub.add_parser('inspect'); i.add_argument('sqlite',type=Path)
    r=sub.add_parser('report'); r.add_argument('manifest',type=Path)
    for parser in (i,r): parser.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): p.error('use a fresh output path')
    result=inspect(a.sqlite) if a.mode=='inspect' else report(json.loads(a.manifest.read_text()),a.manifest.resolve().parent)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
    print(a.out)


if __name__=='__main__': main()
