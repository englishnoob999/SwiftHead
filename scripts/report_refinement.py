#!/usr/bin/env python3
"""Print fastest refinement per physical M, separately for bitwise matching rows."""
import argparse
import csv
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('result',type=Path);a=p.parse_args()
    path=a.result/'profile.csv' if a.result.is_dir() else a.result
    with path.open() as f:rows=list(csv.DictReader(f))
    groups={}
    for r in rows:groups.setdefault((int(r['m']),r['mode']),[]).append(r)
    print(f'{"M":>5} {"Mode":>6} {"Fastest":>12} {"us":>10} {"gain":>8} {"exact":>6} {"Best exact":>12} {"us":>10} {"gain":>8} {"reuse":>7} {"Head x":>8} {"Exact head x":>12}')
    for (m,mode),rr in sorted(groups.items()):
        best=min(rr,key=lambda r:float(r['refine_us']))
        ex=[r for r in rr if r['bit_exact']=='True']
        e=min(ex,key=lambda r:float(r['refine_us'])) if ex else None
        hx=float(best['head_speedup']) if best.get('head_speedup') else None
        e_name=e['method'] if e else '-';e_us=f"{float(e['refine_us']):.1f}" if e else '-';e_gain=f"{float(e['speedup']):.3f}" if e else '-'
        h=f'{hx:.3f}' if hx is not None else '-'
        eh=f"{float(e['head_speedup']):.3f}" if e and e.get('head_speedup') else '-'
        print(f'{m:5d} {mode:>6} {best["method"]:>12} {float(best["refine_us"]):10.1f} {float(best["speedup"]):8.3f} {best["bit_exact"]:>6} {e_name:>12} {e_us:>10} {e_gain:>8} {float(best["candidate_reuse"]):7.2f} {h:>8} {eh:>12}')

if __name__=='__main__':main()
