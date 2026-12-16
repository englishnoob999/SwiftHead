#!/usr/bin/env python3
"""Compare matched TP1 and TP2 runs without confusing TP scaling and SwiftHead gain."""
import argparse,json
from pathlib import Path


def read(p):return json.loads(p.read_text())


def collect(root):
    result={}
    for p in sorted(root.rglob('summary.json')):
        r=read(p)
        if 'batch_size' not in r or 'output_tok_s' not in r or not r.get('speculative_config'):continue
        k=(int(r['batch_size']),p.parent.parent.name if p.parent.name.startswith('m') else p.parent.name)
        if k in result and result[k]!=r:raise ValueError(f'duplicate mismatched result {k}: {p}')
        result[k]=r
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('tp1',type=Path);p.add_argument('tp2',type=Path);p.add_argument('--method',default='swifthead-both_2');a=p.parse_args()
    x,y=collect(a.tp1),collect(a.tp2)
    print(' B | TP1 stock | TP1 swift | TP2 stock | TP2 swift | TP1 gain | TP2 gain | Stock scale | Swift scale | Accept delta TP2 (pp)')
    n=0
    for b in sorted({b for b,m in x}&{b for b,m in y}):
        if not all((b,m) in z for z in (x,y) for m in ('stock',a.method)):continue
        s1,h1,s2,h2=(z[(b,m)] for z in (x,y) for m in ('stock',a.method))
        if any(r.get('tensor_parallel_size')!=t for r,t in zip((s1,h1,s2,h2),(1,1,2,2))):raise ValueError(f'wrong TP at B{b}')
        for field in ('max_tokens','temperature','top_k','top_p','quick_bench'):
            if len({r.get(field) for r in (s1,h1,s2,h2)})!=1:raise ValueError(f'unmatched {field} at B{b}')
        for field in ('method','model','num_speculative_tokens','draft_sample_method'):
            if len({r['speculative_config'].get(field) for r in (s1,h1,s2,h2)})!=1:raise ValueError(f'unmatched speculative {field} at B{b}')
        st1,sw1,st2,sw2=(r['output_tok_s'] for r in (s1,h1,s2,h2))
        delta=h2.get('spec_acceptance_rate');base=s2.get('spec_acceptance_rate');acc='-' if delta is None or base is None else f'{(delta-base)*100:+.2f}'
        print(f'{b:3d} | {st1:9.2f} | {sw1:9.2f} | {st2:9.2f} | {sw2:9.2f} | {sw1/st1-1:+8.2%} | {sw2/st2-1:+8.2%} | {st2/st1:10.3f}x | {sw2/sw1:10.3f}x | {acc:>8}')
        n+=1
    if not n:p.error('no matched complete speculative results')
    print('Note: TP2 candidate budget is per rank; draft TP may differ. Check settings.json and routes.json before attributing differences to communication.')


if __name__=='__main__':main()
