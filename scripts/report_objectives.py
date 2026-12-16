"""Report recall with fitting and allocation exponents, including legacy runs."""
import argparse,csv,json,statistics
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('roots',nargs='+',type=Path);a=p.parse_args()
print(f"{'Fit':>8} {'p':>2} {'q':>2} {'a':>2} {'Bits':>6} {'K':>6} {'Rows':>6} {'Recall':>10} {'Full':>10} {'P1':>10} {'Worst':>10} {'Top1':>10}")
for root in a.roots:
    for d in sorted(root.glob('bit_*'),key=lambda x:float(x.name[4:])):
        manifest=json.loads((d/'manifest.json').read_text());settings=json.loads((d/'settings.json').read_text())
        if not manifest['all_requested_success']:raise RuntimeError(f'incomplete {d}')
        with (d/'m1_mixed_pop'/'comparison.csv').open() as f:rows=list(csv.DictReader(f))
        with (d/'m1_mixed_pop'/'steps.csv').open() as f:steps=list(csv.DictReader(f))
        for r in sorted(rows,key=lambda x:int(x['fp16_candidates'])):
            ss=[s for s in steps if s['label']==r['label']]
            if not ss or len(ss)!=int(r['rows']) or any(int(s['rows'])!=1 or int(s['topk_total'])!=settings['top_k'] for s in ss):raise ValueError(f'invalid per-row metrics {d} {r["label"]}')
            z=sorted(int(s['candidate_hits'])/int(s['topk_total']) for s in ss)
            mean=statistics.mean(z);full=sum(v==1 for v in z)/len(z)
            if abs(mean-float(r['candidate_recall']))>1e-8:raise ValueError('inconsistent recall')
            print(f"{settings.get('importance','uniform'):>8} {settings.get('loss_p',2):2d} {settings.get('norm_q',2) if settings.get('importance')=='rmsnorm' else 0:2d} {settings.get('alloc_q',2) if settings.get('importance')=='rmsnorm' else 0:2d} {settings['bits']:6g} {int(r['fp16_candidates']):6} {len(z):6} {mean:10.4%} {full:10.4%} {z[int(.01*(len(z)-1))]:10.4%} {z[0]:10.4%} {float(r['top1_match']):10.4%}")
