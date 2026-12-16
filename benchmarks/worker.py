"""One process owns one M and one method family. No vLLM patch."""
import argparse,gc,inspect,json,os,statistics as st,sys,traceback
from pathlib import Path
from .common import dump,csvwrite,split_indices,sampling_specs,coarse_configs,quantile


def read_capture(root):
    """Read identical v076/v088 row order to v140; do not retain dense reference tensors."""
    import torch
    meta=json.loads((root/'head_meta.json').read_text()); manifest=json.loads((root/'manifest.json').read_text())
    if not manifest.get('complete') or not manifest.get('files'): raise ValueError('incomplete capture')
    rows=[]
    for name in manifest['files']:
        z=torch.load(root/name,map_location='cpu',weights_only=True); h=z['hidden']
        if h.ndim!=2 or h.shape[1]!=meta['k'] or h.dtype!=torch.float16 or not torch.isfinite(h).all(): raise ValueError('invalid capture hidden state')
        if manifest.get('kind') not in ('prefill_hidden_only_v088','swifthead_hidden_v1','swifthead_synthetic_v1','swifthead_decode_v1'):
            r=z['reference']
            if r.shape!=(len(h),meta['vocab']) or r.dtype!=torch.float16 or len(z['tokens'])!=len(h) or not torch.isfinite(r).all(): raise ValueError('invalid v076 reference')
        rows.append(h); del z
        if 'r' in locals(): del r
    hs=torch.cat(rows)
    if not len(hs): raise ValueError('empty capture')
    if manifest.get('kind') in ('prefill_hidden_only_v088','swifthead_hidden_v1','swifthead_synthetic_v1','swifthead_decode_v1') and len(hs)!=manifest['rows']: raise ValueError('capture row mismatch')
    return hs,meta


from ..assets import load_asset as load_mixed

def mixed_logits(h,x,k,coarse,selector,refiner):
    return h.project(x,k,route=coarse[0],warps=coarse[1],rp=coarse[2],tile=coarse[3],selector=selector,refiner=refiner)

def top_output(z,k):
    return z.max(1,keepdim=True) if k==1 else z.topk(k,dim=1)


def dense_flash(ids,vals,n):
    import torch
    if ids.shape!=vals.shape or bool(((ids<0)|(ids>=n)).any()) or not bool(torch.isfinite(vals).all()): raise ValueError('invalid FlashHead candidates')
    ids=ids.long()
    if bool((ids.sort(1).values.diff(dim=1)==0).any()): raise ValueError('duplicate FlashHead candidate')
    return torch.full((len(vals),n),-torch.inf,device=vals.device,dtype=vals.dtype).scatter_(1,ids,vals)


def quality_batch(ref,z,ids,outv,outi,specs):
    """Untimed, common stable mathematical sampling reference; not RNG equality."""
    import torch
    from .metrics import sorted_logits,distribution,compare
    m,n=ref.shape; k=outi.shape[1]; ids=ids.long(); outi=outi.long()
    if not bool(((ids>=0)&(ids<n)).all()) or not bool(((outi>=0)&(outi<n)).all()): raise ValueError('invalid ID')
    if bool((ids.sort(1).values.diff(dim=1)==0).any()): raise ValueError('duplicate selected ID')
    if bool(torch.isnan(z).any()|torch.isposinf(z).any()) or not bool(torch.isfinite(outv).all()): raise ValueError('invalid output')
    if not torch.equal(outv,z.gather(1,outi)): raise ValueError('Top-k returned inconsistent values')
    gold=ref.topk(k,dim=1).indices; goldv=ref.gather(1,gold)
    hit=(outi[:,:,None]==gold[:,None,:]).any(2)
    candidate=(gold[:,:,None]==ids[:,None,:]).any(2)
    rv=ref.gather(1,ids); zv=z.gather(1,ids).contiguous()
    err=(rv.float()-zv.float()).abs()
    bit=(rv.contiguous().view(torch.int16)!=zv.view(torch.int16))
    result=dict(rows=m,top1_hits=int((outi[:,0]==ref.argmax(1)).sum()),top1_score_hits=int((ref.gather(1,outi[:,:1])[:,0]==ref.amax(1)).sum()),topk_hits=int(hit.sum()),candidate_hits=int(candidate.sum()),topk_total=m*k,head_values=ids.numel(),head_bit_bad=int(bit.sum()),head_abs_sum=float(err.sum()),head_max_abs=float(err.max()),topvalue_bad=int((outv.contiguous().view(torch.int16)!=goldv.contiguous().view(torch.int16)).sum()))
    if not specs:return result,[]
    r=sorted_logits(ref); q=sorted_logits(z); quality=[]
    for spec in specs:
        p=distribution(r,*spec); approx=distribution(q,*spec); stats=compare(p,approx)
        quality.append(dict(spec=spec,tv=stats['tv'].cpu().tolist(),js=stats['js'].cpu().tolist(),mass=stats['reference_mass_in_support'].cpu().tolist(),support_exact=stats['support_exact'].cpu().tolist()))
    return result,quality


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--settings',type=Path,required=True);p.add_argument('--m',type=int,required=True);p.add_argument('--job',choices=['mixed_pop','mixed_mma','mixed_lut','native_int4','flash_fp16','flash_int4'],required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    s=json.loads(a.settings.read_text()); m=a.m; out=a.out;out.mkdir(parents=True,exist_ok=False)
    errors=[];train_rows=[];results=[];quality_rows=[];coarse_rows=[];steps=[]
    def flush():
        for name,rows in [('coarse_train.csv',coarse_rows),('train.csv',train_rows),('comparison.csv',results),('quality.csv',quality_rows),('steps.csv',steps)]: csvwrite(out/name,rows)
        dump(out/'errors.json',errors)
    def error(label,e):
        errors.append(dict(label=label,error=f'{type(e).__name__}: {e}',traceback=traceback.format_exc()));flush();print('[swifthead] ERROR',label,e,flush=True)
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',VLLM_MARLIN_USE_ATOMIC_ADD='0');os.environ.pop('VLLM_BATCH_INVARIANT',None)
    import torch
    import torch.nn.functional as F
    from ..assets import load_model
    from .common import capture
    from .common import gpu_snapshot,sha
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    if hasattr(torch.backends.cuda.matmul,'allow_fp16_accumulation'):torch.backends.cuda.matmul.allow_fp16_accumulation=False
    specs=sampling_specs(s['sampling']); outk=s['top_k']; sampled=s.get('operation','head')=='sample'
    from ..sampler import sample_candidates,sample_dense
    if sampled:
        temp,sk,sp=specs[0]; sample_kw=dict(temperature=temp,top_k=sk,top_p=sp)
    with torch.inference_mode():
        hs,meta=read_capture(Path(s['capture']));w,wm=load_model(Path(s['model']),'cuda')
        if any(meta[k]!=wm[k] for k in ('n','k','vocab','sha256_fp16')) or w.shape[0]!=meta['vocab']:raise ValueError('capture/model mismatch or padded vocab unsupported')
        n,d=w.shape;dev=w.device
        if max([outk,*s['candidates'],*[k for _,k,_ in specs]])>n:raise ValueError('k exceeds vocabulary')
        if not bool(torch.isfinite(w).all()):raise ValueError('nonfinite weight')
        train,hold=split_indices(len(hs),m,s['train_batches'],s['holdout_batches']);xx=hs[train[0]].to(dev).contiguous(); sx=xx.clone()
        # Both candidate and dense baseline use same graph-capture helper and clock as v140.
        # Explicit uniform inputs are shared across methods and change per batch.
        # Uniform generation and input copies are outside timed graph replays.
        rng=torch.Generator(device='cpu').manual_seed(s.get('seed',1420000)+m)
        uniforms=torch.rand(m,generator=rng).to(dev)
        def dense_fn():
            z=F.linear(sx,w)
            return (sample_dense(z,**sample_kw,uniform=uniforms),z) if sampled else top_output(z,outk)
        sg,sy=capture(dense_fn,dev)
        manifest=dict(complete=False,job=a.job,m=m,settings=s,identity=wm['sha256_fp16'],capture_rows=len(hs),train_indices=train,holdout_indices=hold,clock='cuda_graph_event',operation='sample' if sampled else 'head',rng='explicit_uniform_input_outside_timing' if sampled else 'none',torch=str(torch.__version__),gpu=gpu_snapshot())
        dump(out/'manifest.json',manifest)
        def bench(g):
            zs=[]
            for _ in range(s['rounds']):
                e0=torch.cuda.Event(enable_timing=True); e1=torch.cuda.Event(enable_timing=True); e0.record()
                for _ in range(s['iters']):g.replay()
                e1.record(); e1.synchronize();zs.append(e0.elapsed_time(e1)*1000/s['iters'])
            return st.median(zs)
        def clean():
            gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
        def measure_coarse(h,c):
            g=y=None
            try:
                g,y=capture(lambda:h.coarse(xx,*c),dev); times=[]
                for ix in train:
                    xx.copy_(hs[ix].to(dev));g.replay()
                    if y.shape!=(m,n) or not bool(torch.isfinite(y).all()): raise ValueError('invalid coarse output')
                    times.append(bench(g))
                return st.mean(times)
            finally:
                if g is not None:torch.cuda.synchronize();g.reset()
                del g,y;clean()
        def evaluate(fn,label,method,config,indices,phase):
            g=y=None; per=[]; measurements=[]; qrows=[]
            try:
                g,y=capture(fn,dev)
                for i,ix in enumerate(indices):
                    x=hs[ix].to(dev).contiguous();xx.copy_(x);sx.copy_(x)
                    if sampled:
                        # Stable paired inputs across configs, train/holdout and worker jobs.
                        r=torch.Generator(device='cpu').manual_seed(s.get('seed',1420000)+int(ix[0]))
                        uniforms.copy_(torch.rand(m,generator=r).to(dev))
                    g.replay();sg.replay();ref=F.linear(x,w)
                    if sampled:
                        token,selected,val=y;z=dense_flash(selected,val,n)
                        if not torch.equal(sy[1],ref):raise ValueError('dense graph/reference mismatch')
                        v,iid=top_output(z,outk)
                        # Untimed: check that samples lie in the mathematical retained support.
                        # Boundary ties/float32 cutoffs can differ; report rather than certify.
                        from .metrics import sorted_logits,distribution
                        dist=dref=None
                        if not s.get('speed_only'):
                            dist=distribution(sorted_logits(z),*specs[0]);dref=distribution(sorted_logits(ref),*specs[0])
                        if not bool(((token>=0)&(token<n)&(sy[0]>=0)&(sy[0]<n)).all()):raise ValueError('invalid sampled token')
                        support_miss=int((dist.gather(1,token[:,None])==0).sum()) if dist is not None else 0
                        dense_support_miss=int((dref.gather(1,sy[0][:,None])==0).sum()) if dref is not None else 0
                        token_match=int((token==sy[0]).sum())
                    else:
                        if not torch.equal(sy[0],top_output(ref,outk)[0]):raise ValueError('dense graph/reference mismatch')
                        v,iid,selected,val=y
                        z=val if not method.startswith('flashhead') else dense_flash(selected,val,n)
                    metrics,quality=quality_batch(ref,z,selected,v,iid,specs if phase=='holdout' and not s.get('speed_only') else [])
                    if sampled and not s.get('speed_only'):metrics.update(sample_token_matches=token_match,sample_support_misses=support_miss,dense_sample_support_misses=dense_support_miss)
                    # Old refinement is close to FP16, not bit-exact. Report errors, reject severe failure.
                    if not method.startswith('flashhead'):
                        torch.testing.assert_close(z.gather(1,selected.long()),ref.gather(1,selected.long()),atol=.025,rtol=.004)
                    if i%2: us,base=bench(g),bench(sg)
                    else: base,us=bench(sg),bench(g)
                    per.append(metrics);measurements.append((us,base));qrows.extend(quality)
                    if phase=='holdout':steps.append(dict(m=m,job=a.job,label=label,batch=i,us=us,reference_us=base,**metrics))
                total=lambda k:sum(r[k] for r in per)
                row=dict(m=m,job=a.job,label=label,method=method,phase=phase,config=json.dumps(config,sort_keys=True),status='ok',rows=total('rows'),batches=len(indices),mean_us=st.mean(t[0] for t in measurements),p95_us=quantile([t[0] for t in measurements],.95),reference_us=st.mean(t[1] for t in measurements),paired_speedup=st.median(b/u for u,b in measurements),ratio_of_means=st.mean(b for u,b in measurements)/st.mean(u for u,b in measurements),top1_match=total('top1_hits')/total('rows'),top1_score_match=total('top1_score_hits')/total('rows'),topk_recall=total('topk_hits')/total('topk_total'),candidate_recall=total('candidate_hits')/total('topk_total'),head_bit_bad=total('head_bit_bad'),head_values=total('head_values'),head_mae=total('head_abs_sum')/total('head_values'),head_max_abs=max(r['head_max_abs'] for r in per),topvalue_bad=total('topvalue_bad'),**config)
                row['operation']='sample' if sampled else 'head'
                if sampled and not s.get('speed_only'):row.update(sample_token_agreement=total('sample_token_matches')/total('rows'),sample_support_misses=total('sample_support_misses'),dense_sample_support_misses=total('dense_sample_support_misses'))
                if phase=='holdout' and not s.get('speed_only'):
                    for spec in specs:
                        qs=[q for q in qrows if q['spec']==spec]; tv=[v for q in qs for v in q['tv']]
                        if len(tv)!=row['rows']:raise RuntimeError('quality coverage mismatch')
                        quality_rows.append(dict(m=m,label=label,method=method,temperature=spec[0],top_k=spec[1],top_p=spec[2],rows=len(tv),tv_mean=st.mean(tv),tv_p95=quantile(tv,.95),tv_max=max(tv),js_mean=st.mean(v for q in qs for v in q['js']),reference_mass_in_support_mean=st.mean(v for q in qs for v in q['mass']),support_exact=st.mean(v for q in qs for v in q['support_exact'])))
                return row
            finally:
                if g is not None:torch.cuda.synchronize();g.reset()
                del g,y;clean()
        if a.job.startswith('mixed') or a.job=='native_int4':
            family=a.job.split('_')[1]
            if family=='int4':
                from ..native import NativeQuantHead
                h=NativeQuantHead(w,n,0); bits=4
            else:
                h=load_mixed(w,wm,Path(s['mixed_asset'])); bits=h.weight_bits;manifest['mixed_asset_sha']=sha(s['mixed_asset'])
            if family!='int4' and bits!=s['bits']:raise ValueError('asset bits do not match requested bits')
            manifest['weight_bits']=bits
            if family!='int4':
                layout='packed_mma' if family=='mma' else 'packed'
                manifest['coarse_layout_bytes']=sum(t.numel()*t.element_size() for name,t in h.named_buffers() if name not in ('fp16','packed','packed_mma') or name==layout)
                manifest['retained_fp16_bytes']=w.numel()*w.element_size()
            dump(out/'manifest.json',manifest)
            from ..kernels.warp import extension
            extension()
            if family=='mma':
                from ..kernels.mma import extension as mma
                mma()
            # Numerical check on a real train batch using original v060/v062 reference.
            refx=hs[train[0]].to(dev).contiguous()
            approx=h.coarse(refx) if family=='int4' else (h.reference(refx,True) if family=='pop' else h.tc_reference(refx,'mma_fp16') if family=='mma' else h.reference(refx))
            configs=[]
            for c in coarse_configs(family,m,d):
                label='_'.join(map(str,c))
                try:
                    y0=h.coarse(refx,*c);torch.testing.assert_close(y0,approx,atol=.06,rtol=.006);del y0
                    us=measure_coarse(h,c);coarse_rows.append(dict(m=m,job=a.job,config=label,mean_us=us));configs.append((us,c));flush()
                except Exception as e:error(label,e)
            del approx,refx;clean()
            if not configs:raise RuntimeError('no valid coarse config')
            short=[c for _,c in sorted(configs)[:s['coarse_shortlist']]]
            for k in s['candidates']:
                candidates=[]
                for c in short:
                    for sel in s['selectors']:
                        for refiner in s['refiners']:
                            cfg=dict(weight_bits=bits,fp16_candidates=k,route=c[0],warps=c[1],rows_per_warp=c[2],tile=c[3],selector=sel,refiner=refiner)
                            label=f'{bits:g}bit_{family}_k{k}_{c[0]}_{c[1]}w_{c[2]}r_{c[3]}t_{sel}_{refiner}'
                            def fn(c=c,k=k,sel=sel,refiner=refiner):
                                if sampled:
                                    if family=='int4':val,ids=h.candidates(xx,k,selector=sel,refiner=refiner)
                                    else:val,ids=h.candidates(xx,k,route=c[0],warps=c[1],rp=c[2],tile=c[3],selector=sel,refiner=refiner)
                                    return sample_candidates(val,ids,**sample_kw,uniform=uniforms),ids,val
                                if family=='int4':
                                    from ..selection import candidate_ids,from_ids
                                    z=h.coarse(xx);ids=candidate_ids(z,k,n,sel)
                                    if refiner in ('warp4','warp8'):z=extension().refine(xx,w,ids,z,int(refiner[-1]))
                                    else:z=from_ids(xx,z,w,ids,'tiled')
                                else:z,ids=mixed_logits(h,xx,k,c,sel,refiner)
                                v,i=top_output(z,outk);return v,i,ids,z
                            try:
                                row=evaluate(fn,label,('native_int4' if family=='int4' else f'swifthead_{bits:g}'),cfg,train,'train');train_rows.append(row);candidates.append((row,fn,cfg));flush();print('[swifthead] train',m,label,round(row['mean_us'],2),flush=True)
                            except Exception as e:error(label,e)
                if not candidates:raise RuntimeError(f'no valid mixed K={k}')
                win,fn,cfg=min(candidates,key=lambda t:(t[0]['mean_us'],t[0]['label']))
                row=evaluate(fn,win['label'],('native_int4' if family=='int4' else f'swifthead_{bits:g}'),cfg,hold,'holdout');results.append(row);flush();print('[swifthead] holdout',m,row['label'],round(row['mean_us'],2),'recall',row['topk_recall'],flush=True)
        else:
            precision=a.job.split('_')[1]
            from .clustering import get_flash
            from .flashhead import FlashIndex,compact_result
            if s['flash_backends']!=['official']:raise ValueError('SIMT is retired; use the upstream sparse kernel')
            root=Path(s['flashhead_repo']).resolve();official=None
            if 'official' in s['flash_backends']:
                expected=root/'src/flash_head/fused.py'
                if not expected.is_file():raise FileNotFoundError('run scripts/fetch_flashhead.sh first')
                sys.path.insert(0,str(root/'src'));from flash_head import fused as official
                if Path(inspect.getsourcefile(official.block_sparse_logits)).resolve()!=expected:raise RuntimeError('unexpected upstream import')
                manifest['upstream_sha']=sha(expected)
                if manifest['upstream_sha']!=s['flash_upstream_sha']:raise RuntimeError('upstream source changed after launch')
            c,mp,asset_path=get_flash(w,wm['sha256_fp16'],s['flash_cluster_size'],s['cluster_iters'],s['cluster_seed'],Path(s['cluster_cache']),Path(s['flash_cluster_asset']) if s['flash_cluster_asset'] else None)
            h=FlashIndex(w,c,mp,precision);manifest['flash_cluster_sha']=sha(asset_path);dump(out/'manifest.json',manifest)
            for probes in s['flash_probes']:
                if probes>h.c or probes*h.size<outk:raise ValueError('invalid probe count')
                for backend in s['flash_backends']:
                    cfg=dict(precision=precision,probes=probes,backend=backend,scope='upstream_sparse_kernel_custom_clustering_common_sampler');label=f'flash_{precision}_p{probes}_upstream_kernel'
                    def fn(probes=probes,backend=backend):
                        cs=h.select(xx,probes);ids=h.map[cs].reshape(m,probes*h.size)
                        val=official.block_sparse_logits(xx,h.packed.view(-1),cs,h.c,h.size)
                        if sampled:return sample_candidates(val,ids,**sample_kw,uniform=uniforms),ids,val
                        v,i=compact_result(val,ids,outk,n);return v,i,ids,val
                    # Report each fixed probe/backend configuration; never choose fastest on holdout.
                    try:
                        row=evaluate(fn,label,'flashhead_upstream_kernel',cfg,hold,'holdout');results.append(row);flush();print('[swifthead] holdout',m,label,round(row['mean_us'],2),'recall',row['topk_recall'],flush=True)
                    except Exception as e:error(label,e)
        if not results:raise RuntimeError('no holdout results')
        torch.cuda.synchronize();sg.reset();del sg,sy;clean();flush();manifest.update(complete=True,all_requested_success=not errors,errors=len(errors));dump(out/'manifest.json',manifest)

if __name__=='__main__':main()
