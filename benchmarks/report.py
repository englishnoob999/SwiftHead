import argparse,csv,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--temperature',type=float,default=.6);p.add_argument('--top-k',type=int,default=20);p.add_argument('--top-p',type=float,default=.95);p.add_argument('--pareto-only',action='store_true');a=p.parse_args()
    root=a.out;meta=json.loads((root/'manifest.json').read_text());print(meta)
    if meta.get('capture_kind')=='swifthead_synthetic_v1':print('SYNTHETIC inputs: latency and numerical diagnostics only, NOT model quality evidence.')
    if meta.get('speed_only'):print('Speed-only: sampling distribution metrics omitted.')
    with (root/'comparison.csv').open() as f:rows=list(csv.DictReader(f))
    with (root/'pareto.csv').open() as f:q=list(csv.DictReader(f))
    quality={(int(r['m']),r['label']):r for r in q if abs(float(r['temperature'])-a.temperature)<1e-8 and int(r['top_k'])==a.top_k and abs(float(r['top_p'])-a.top_p)<1e-8}
    print('M method label mean_us dense_us speedup(mean ratio) top1% output_topk_recall% candidate_recall% TV_mean% TV_p95% head_bit_bad/head_values pareto')
    for r in sorted(rows,key=lambda r:(int(r['m']),float(r['mean_us']))):
        z=quality.get((int(r['m']),r['label']),{});front=z.get('pareto','-')
        if a.pareto_only and front!='True':continue
        def pc(key):return f'{float(z[key])*100:.4f}' if key in z else '-'
        print(r['m'],r['method'],r['label'],f"{float(r['mean_us']):.2f}",f"{float(r['reference_us']):.2f}",f"{float(r['ratio_of_means']):.3f}",*[f'{float(r[k])*100:.3f}' for k in ('top1_match','topk_recall','candidate_recall')],pc('tv_mean'),pc('tv_p95'),f"{r['head_bit_bad']}/{r['head_values']}",front)
    if not quality:print('No matching sampling spec; see quality.csv for available specs.')
    print('Operation:', ', '.join(sorted({r.get('operation','head') for r in rows})), '| CUDA Graph; approximate methods, no certificate. TV computed outside timing. Sample mode uses shared explicit uniforms (RNG generation excluded). See comparison.csv for sample support diagnostics and errors.json for incomplete trials.')
if __name__=='__main__':main()
