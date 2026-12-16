"""Prepare/reuse deterministic benchmark inputs (not calibration data)."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path


def prepare(model,mode,rows=2048,seed=42,decode_tokens=64,chunk_tokens=512,root=Path('captures')):
    from ..assets import resolve_model
    model=resolve_model(model)
    key=json.dumps(dict(model=str(model),mode=mode,rows=rows,seed=seed,decode_tokens=decode_tokens,chunk_tokens=chunk_tokens),sort_keys=True)
    target=root/f'{mode}_{hashlib.sha256(key.encode()).hexdigest()[:16]}'
    expected='swifthead_synthetic_v1' if mode=='synthetic' else 'swifthead_decode_v1'
    if target.exists():
        try:
            m=json.loads((target/'manifest.json').read_text())
            if not (m.get('complete') and m.get('kind')==expected and m.get('rows')==rows and (target/'head_meta.json').is_file() and all((target/f).is_file() for f in m['files'])):
                raise ValueError('invalid capture')
        except (OSError,ValueError,KeyError) as exc:
            raise RuntimeError(f'Incomplete capture: {target}. Move it aside before retrying.') from exc
        print('[swifthead] reuse benchmark inputs:',target,file=sys.stderr)
    else:
        print('[swifthead] generate benchmark inputs:',target,file=sys.stderr)
        subprocess.run([sys.executable,'-m','swifthead.benchmarks.capture','--model',str(model),'--out',str(target),'--'+mode,'--rows',str(rows),'--seed',str(seed),'--decode-tokens',str(decode_tokens),'--chunk-tokens',str(chunk_tokens)],check=True,stdout=sys.stderr)
    return target.absolute()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True);p.add_argument('--mode',choices=['synthetic','prompts'],required=True);p.add_argument('--rows',type=int,default=2048);p.add_argument('--seed',type=int,default=42);p.add_argument('--decode-tokens',type=int,default=64);p.add_argument('--chunk-tokens',type=int,default=512);a=p.parse_args()
    print(prepare(a.model,a.mode,a.rows,a.seed,a.decode_tokens,a.chunk_tokens))
if __name__=='__main__':main()
