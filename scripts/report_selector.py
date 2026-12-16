#!/usr/bin/env python3
"""Show fastest head per family/M and quality diagnostics; all rows in profile.csv."""
import argparse,csv
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('roots',nargs='+',type=Path);p.add_argument('--all',action='store_true');a=p.parse_args()
for root in a.roots:
    rows=list(csv.DictReader((root/'profile.csv').open()))
    print('\n'+str(root))
    print(f'{"M":>5} {"Family":>14} {"Method":>30} {"Coarse+Sel":>11} {"Head us":>10} {"Head x":>8} {"Top1":>8} {"Recall20":>9} {"Overlap":>9} {"Graph":>8}')
    for m in sorted({int(r['m']) for r in rows}):
        for family in dict.fromkeys(r['family'] for r in rows if int(r['m'])==m):
            group=sorted([r for r in rows if int(r['m'])==m and r['family']==family],key=lambda r:float(r['head_us']))
            for r in group if a.all else group[:1]:
                print(f'{m:5} {family:>14} {r["method"]:>30} {float(r["coarse_select_us"]):11.1f} {float(r["head_us"]):10.1f} {float(r["head_x"]):8.3f} {float(r["top1cov"]):8.4f} {float(r["recall20"]):9.4f} {float(r["global_overlap"]):9.4f} {r["graph_set_overlap"][:8]:>8}')
