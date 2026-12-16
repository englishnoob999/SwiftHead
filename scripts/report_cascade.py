#!/usr/bin/env python3
"""Compare direct and cascade at each K; report fastest by method, not a quality guarantee."""
import argparse,csv
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('result',type=Path);a=p.parse_args()
    path=a.result/'profile.csv' if a.result.is_dir() else a.result
    with path.open() as f:rows=list(csv.DictReader(f))
    print(f'{"M":>5} {"K":>5} {"Method":>12} {"Refiner":>8} {"Head us":>10} {"Head x":>8} {"Top1":>8} {"Full20":>8} {"Recall20":>9} {"Recall100":>9} {"vs full K":>10}')
    groups={};baselines={}
    for r in rows:
        m,k=int(r['m']),int(r['k']);groups.setdefault((m,k,r['method']),[]).append(r)
        if r['method']=='direct' and k==int(r['initial']):baselines[m]=min(baselines.get(m,float('inf')),float(r['head_us']))
    for (m,k,method),rr in sorted(groups.items()):
        r=min(rr,key=lambda x:float(x['head_us']));t=float(r['head_us']);rel=baselines.get(m,float('nan'))/t
        print(f'{m:5d} {k:5d} {method:>12} {r["refiner"]:>8} {t:10.1f} {float(r["head_speedup"]):8.3f} {float(r["top1cov"]):8.4f} {float(r["full20"]):8.4f} {float(r["recall20"]):9.4f} {float(r["recall100"]):9.4f} {rel:10.3f}')

if __name__=='__main__':main()
