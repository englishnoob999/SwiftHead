#!/usr/bin/env python3
"""Summarize actual head route rows separately from plugin coverage."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
files=list(a.root.glob('*/spec/*/summary.json'))+list(a.root.glob('*/ar/*/summary.json'))+list(a.root.glob('spec/m*/*/summary.json'))+list(a.root.glob('ar/m*/*/summary.json'))
seen=set()
print('Path | Role | Packed | Humming | Compact | Native | Total recorded')
for f in sorted(files):
    if f.resolve() in seen:continue
    seen.add(f.resolve());r=json.loads(f.read_text())
    for role in ('target','draft'):
        v=[r.get(f'{role}_{b}_rows',0) or 0 for b in ('packed','humming','compact','native')];total=sum(v)
        if total:print(f'{f.parent.relative_to(a.root)} | {role} | '+ ' | '.join(f'{n} ({n/total:.1%})' for n in v)+f' | {total}')
