#!/usr/bin/env python3
"""Compare fresh C1 baseline/candidate memory reports on every PP/TP rank."""
import argparse
import json
from pathlib import Path

MARKER = 'SM80_MEMORY_REPORT '
PHASES = ('before_profile','after_profile','before_capture','after_capture','graph_accounting')
SHAPE = ('tp','pp','max_model_len','batch_tokens','max_num_seqs','spec_tokens','enforce_eager')


def read_reports(paths):
    decoder = json.JSONDecoder()
    result = []
    for path in paths:
        with open(path,encoding='utf-8',errors='replace') as f:
            for number,line in enumerate(f,1):
                if MARKER in line:
                    try:
                        x,_ = decoder.raw_decode(line.split(MARKER,1)[1].lstrip())
                    except ValueError as exc:
                        raise ValueError(f'{path}:{number}: invalid memory report') from exc
                    result.append(x)
    return result


def collect(rows,stages,tight):
    grouped = {}
    for x in rows:
        if x.get('schema') != 1 or x['phase'] not in PHASES:
            raise ValueError('unexpected memory report schema/phase; require fresh automatic KV profiling')
        if x['tp']!=8 or x['pp']!=stages or x['max_num_seqs']!=1 or x['c1_indexer_workspace']!=tight:
            raise ValueError('unexpected topology or experiment flag')
        key=(x['stage'],x['tp_rank'])
        if not 0<=key[0]<stages or not 0<=key[1]<8:
            raise ValueError('invalid stage or TP rank')
        phases=grouped.setdefault(key,{})
        if x['phase'] in phases and phases[x['phase']]!=x:
            raise ValueError('conflicting duplicate phase; use logs from one startup')
        phases[x['phase']]=x
    if set(grouped)!={(s,t) for s in range(stages) for t in range(8)}:
        raise ValueError('missing PP stage or TP lane logs')
    if len({p['before_profile']['rank'] for p in grouped.values() if 'before_profile' in p})!=stages*8:
        raise ValueError('missing/duplicate global rank identity')
    for phases in grouped.values():
        if not all(p in phases for p in PHASES[:2]):
            raise ValueError('incomplete before/after memory profiling')
        pre=phases['before_profile']
        for x in phases.values():
            if x['rank']!=pre['rank'] or x['total_bytes']!=pre['total_bytes']:
                raise ValueError('inconsistent rank/device identity')
            if any(x[k]!=pre[k] for k in SHAPE if k!='max_model_len'):
                raise ValueError('inconsistent runtime shape')
    return grouped


def compare(baseline,candidate,stages):
    a,b=collect(baseline,stages,False),collect(candidate,stages,True)
    ranks=[]
    for key in sorted(a):
        aa,bb=a[key],b[key]
        pre_a,pre_b=aa['before_profile'],bb['before_profile']
        post_a,post_b=aa['after_profile'],bb['after_profile']
        if (any(pre_a[k]!=pre_b[k] for k in SHAPE+('total_bytes','rank','requested_bytes'))
                or any(post_a[k]!=post_b[k] for k in SHAPE+('requested_bytes',))):
            raise ValueError(f'{key}: baseline/candidate settings differ')
        if len(post_a['scratch_lane_bytes'])!=len(post_b['scratch_lane_bytes']):
            raise ValueError(f'{key}: workspace lane count changed')
        capture=all(p in aa and p in bb for p in PHASES[2:])
        fit_equal=(aa['after_capture']['max_model_len']==bb['after_capture']['max_model_len']) if capture else None
        ranks.append(dict(stage=key[0],tp_rank=key[1],rank=pre_a['rank'],
            before_profile_free_delta_bytes=pre_b['free_bytes']-pre_a['free_bytes'],
            baseline_scratch_bytes=sum(post_a['scratch_lane_bytes']),
            candidate_scratch_bytes=sum(post_b['scratch_lane_bytes']),
            scratch_saved_bytes=sum(post_a['scratch_lane_bytes'])-sum(post_b['scratch_lane_bytes']),
            baseline_kv_budget_bytes=post_a['available_kv_bytes'],
            candidate_kv_budget_bytes=post_b['available_kv_bytes'],
            kv_budget_gain_bytes=post_b['available_kv_bytes']-post_a['available_kv_bytes'],
            baseline_graph_estimate_bytes=post_a['graph_estimate_bytes'],
            candidate_graph_estimate_bytes=post_b['graph_estimate_bytes'],
            capture_complete=capture,post_capture_context_equal=fit_equal,
            baseline_graph_actual_bytes=aa['after_capture']['graph_actual_bytes'] if capture else None,
            candidate_graph_actual_bytes=bb['after_capture']['graph_actual_bytes'] if capture else None))
    return dict(schema=1,stages=stages,workers=len(ranks),
        baseline_min_rank_kv_budget_bytes=min(x['baseline_kv_budget_bytes'] for x in ranks),
        candidate_min_rank_kv_budget_bytes=min(x['candidate_kv_budget_bytes'] for x in ranks),
        min_rank_gain_bytes=min(x['kv_budget_gain_bytes'] for x in ranks),
        max_rank_gain_bytes=max(x['kv_budget_gain_bytes'] for x in ranks),
        max_abs_initial_free_delta_bytes=max(abs(x['before_profile_free_delta_bytes']) for x in ranks),
        complete_capture_logs=all(x['capture_complete'] for x in ranks),
        ranks=ranks,gate='MEMORY_DIAGNOSTIC_ONLY_PENDING_REAL_MODEL',
        note='Compare same image/checkpoint/flags/GPU placement manually; min rank budget is not exact context capacity.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',nargs='+',required=True)
    p.add_argument('--candidate',nargs='+',required=True)
    p.add_argument('--stages',type=int,choices=[3,4],default=3)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    result=compare(read_reports(a.baseline),read_reports(a.candidate),a.stages)
    text=json.dumps(result,indent=2,sort_keys=True)
    if a.out:
        a.out.write_text(text+'\n',encoding='utf-8')
    print(text)


if __name__=='__main__':
    main()
