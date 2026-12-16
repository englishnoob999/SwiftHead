#!/usr/bin/env python3
"""Show both baselines, paired outputs, acceptance and actual draft graph rows."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def responses(root):
    return {r['index']: r['token_ids'] for r in read(root/'responses.json')}


def exact(root, base):
    if base is None:
        return '-'
    r=responses(root)
    if not r or r.keys()!=base.keys():
        raise ValueError(f'unpaired outputs: {root}')
    return f'{sum(r[i]==base[i] for i in r)/len(r):.2%}'


def pct(v):
    return '-' if v is None else f'{v:.2%}'


def gain(v, baseline):
    return '-' if baseline is None else f'{v/baseline-1:+.2%}'


def number(v):
    return '-' if v is None else f'{v:.3f}'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    print(f"{'Batch':>5} {'Mode':<5} {'Method':<20} {'tok/s':>10} {'vs AR':>9} {'vs spec':>9} {'Acc':>8} {'Accept':>8} {'AcceptLen':>10} {'TargetCov':>10} {'DraftCov':>10} {'DraftGraph':>11} {'TargetGraph':>11} {'GraphPad':>9} {'Exact AR':>9} {'Exact spec':>10}")
    batches={p.name for p in a.root.glob('m[0-9]*') if p.is_dir()}
    for mode in ('ar','spec'):
        batches.update(p.name for p in (a.root/mode).glob('m[0-9]*') if p.is_dir())
    for batch in sorted(batches,key=lambda x:int(x[1:])):
        def mode_path(mode):
            legacy=a.root/batch/mode
            return legacy if legacy.is_dir() else a.root/mode/batch
        ar=mode_path('ar')/'stock'; spec=mode_path('spec')/'stock'
        ar_s=read(ar/'summary.json') if (ar/'summary.json').is_file() else None
        spec_s=read(spec/'summary.json') if (spec/'summary.json').is_file() else None
        ar_tokens=responses(ar) if ar_s else None
        spec_tokens=responses(spec) if spec_s else None
        if ar_s and spec_s and read(mode_path('ar')/'tasks.json')!=read(mode_path('spec')/'tasks.json'):
            raise ValueError(f'AR/spec tasks differ: {batch}')
        for mode in ('ar','spec'):
            path=mode_path(mode)
            if not path.is_dir():continue
            manifest=path/'manifest.json'
            if not manifest.is_file() or not read(manifest).get('complete'):
                print(f'WARNING: incomplete run: {path}')
            for f in sorted(path.glob('*/summary.json'),key=lambda x:(x.parent.name!='stock',x.parent.name)):
                r=read(f);v=r['output_tok_s']
                print(f"{batch[1:]:>5} {mode:<5} {f.parent.name:<20} {v:10.2f} "
                    f"{gain(v,ar_s['output_tok_s'] if ar_s else None):>9} "
                    f"{gain(v,spec_s['output_tok_s'] if spec_s and mode=='spec' else None):>9} "
                    f"{pct(r['accuracy']):>8} {pct(r.get('spec_acceptance_rate')):>8} "
                    f"{number(r.get('spec_mean_acceptance_length')):>10} "
                    f"{pct(r.get('decode_compact_coverage')):>10} {pct(r.get('draft_head_coverage')):>10} "
                    f"{pct(r.get('draft_graph_coverage')):>11} {pct(r.get('target_graph_coverage')):>11} {pct(1-r['target_graph_rows']/r['target_graph_capacity_rows'] if r.get('target_graph_capacity_rows') else None):>9} {('-' if r.get('quick_bench') else exact(f.parent,ar_tokens)):>9} "
                    f"{('-' if r.get('quick_bench') else exact(f.parent,spec_tokens if mode=='spec' else None)):>10}")


if __name__=='__main__':main()
