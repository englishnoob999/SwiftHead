#!/usr/bin/env python3
"""Summarize actual CUDA stream spans (nested, not additive)."""
import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('roots',nargs='+',type=Path)
    p.add_argument('--phase',choices=['all','spec_decode','decode','other','unknown'],default='spec_decode')
    a=p.parse_args()
    found=False
    for root in a.roots:
        paths=[root] if root.is_file() else sorted(root.rglob('live_profile.json'))
        for path in paths:
            found=True
            summary_path=path.parent/'summary.json'
            summary=json.loads(summary_path.read_text()) if summary_path.exists() else {}
            for rank,r in enumerate(json.loads(path.read_text())):
                print(f'\n{path.parent} rank={rank} B={summary.get("batch_size","?")} compact={summary.get("compact_greedy","?")} stage_eager={r["head_stage_eager"]}')
                print('compact_verify_rows=',summary.get('compact_verify_rows'), 'dense_verify_rows=',summary.get('dense_verify_rows'), 'audit_rows=',summary.get('compact_audit_rows'))
                print(f'{"Stage":32} {"Phase":12} {"Calls":>7} {"GPU mean us":>12} {"p50 us":>10} {"p95 us":>10} {"GPU tot ms":>11} {"Host mean us":>13}')
                for name,phases in r['timings'].items():
                    for phase,s in phases.items():
                        if a.phase!='all' and phase!=a.phase:continue
                        g,h=s['gpu'],s['host']
                        print(f'{name:32} {phase:12} {s["calls"]:7d} {g["mean_us"]:12.2f} {g["p50_us"]:10.2f} {g["p95_us"]:10.2f} {g["total_us"]/1000:11.2f} {h["mean_us"]:13.2f}')
                print(r.get('note',''))
    if not found:p.error('no live_profile.json found')
if __name__=='__main__':main()
