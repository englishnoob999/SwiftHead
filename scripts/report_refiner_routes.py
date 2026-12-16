#!/usr/bin/env python3
"""Actual optional route counts and autotuned configs from routes.json."""
import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    files=sorted(a.root.rglob('routes.json'))
    for f in files:
        data=json.loads(f.read_text());counts=data.get('counts',{});info=data.get('info',{})
        print(f'\n{f.parent.relative_to(a.root)}')
        for role in ('target','draft'):
            prefix=role+'_detail_';rows={k[len(prefix):-5]:v for k,v in counts.items() if k.startswith(prefix) and k.endswith('_rows')}
            if rows:
                total=sum(rows.values())
                for key,n in sorted(rows.items(),key=lambda x:-x[1]):print(f'  {role:6} {key:36} {n:10} ({n/total:6.2%})')
            else:print(f'  {role}: detailed row counts unavailable (enable SWIFTHEAD_DETAIL_ROUTES=1)')
            report=info.get(role+'_hybrid',{}).get('shapes',{})
            if report:
                print('    Tuned shapes (not execution counts):')
                for m,r in sorted(report.items(),key=lambda x:int(x[0])):
                    c=r.get('selected',{});us=r.get('selected_us');print(f'      M={m:>5} {c} {us if us is not None else ""}')
    if not files:raise SystemExit('No routes.json found')
if __name__=='__main__':main()
