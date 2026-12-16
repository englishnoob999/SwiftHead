#!/usr/bin/env python3
"""Show each worker separately; the summary coverage uses rank 0, not rank sums."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
print('Path | Rank | Role | Packed | Humming | Compact | Native | TP winner rows')
for f in sorted(a.root.rglob('routes.json')):
    data=json.loads(f.read_text())
    for worker in data.get('workers',[]):
        counts,info=worker['counts'],worker['info']
        for role in ('target','draft'):
            v=[counts.get(f'{role}_{b}_rows',0) for b in ('packed','humming','compact','native')];total=sum(v)
            if not total:continue
            print(f'{f.parent.relative_to(a.root)} | {info.get("tp_rank")} | {role} | '+' | '.join(f'{n} ({n/total:.1%})' for n in v)+f' | {counts.get("target_tp_winner_rows",0) if role=="target" else "-"}')
