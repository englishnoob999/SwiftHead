"""Combine the fixed-bit runs and one shared FlashHead comparison."""
import argparse
import csv
import json
from pathlib import Path
from .common import csvwrite, pareto, dump
from ..quantization import SUPPORTED_BITS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    a=p.parse_args()
    dirs=[a.root/f'bit_{b:g}' for b in SUPPORTED_BITS]+[a.root/'flashhead']
    settings=[];rows=[];quality=[]
    for d in dirs:
        meta=json.loads((d/'manifest.json').read_text())
        if not meta['all_requested_success']:raise RuntimeError(f'incomplete run: {d}')
        setting=json.loads((d/'settings.json').read_text())
        if d.name=='flashhead' and setting.get('flash_comparison_scope')!='upstream_sparse_kernel_custom_clustering_common_sampler':raise ValueError('Legacy FlashHead results cannot be merged into an official-kernel comparison')
        settings.append(setting)
        for file, dest in [('comparison.csv',rows),('quality.csv',quality)]:
            with (d/file).open() as f:
                for row in csv.DictReader(f):
                    for k in ('m','top_k','temperature','top_p','mean_us','tv_mean','top1_match','topk_recall'):
                        if k in row:row[k]=int(row[k]) if k in ('m','top_k') else float(row[k])
                    dest.append(row)
    for key in ('capture_manifest_sha','capture_meta_sha','capture_part_shas','batch_sizes','train_batches','holdout_batches','top_k','sampling','iters','rounds','model','operation','seed','speed_only','capture_kind'):
        if any(s.get(key)!=settings[0].get(key) for s in settings[1:]):raise ValueError(f'incompatible runs: {key}')
    csvwrite(a.root/'comparison.csv',rows);csvwrite(a.root/'quality.csv',quality);csvwrite(a.root/'pareto.csv',pareto(rows,quality))
    dump(a.root/'manifest.json',dict(complete=True,all_requested_success=True,runs=[d.name for d in dirs],errors=0,speed_only=settings[0].get('speed_only',False),capture_kind=settings[0].get('capture_kind','legacy')))
    print('Merged',len(rows),'configurations into',a.root)
if __name__=='__main__':main()
