"""Generate benchmark input rows from stock vLLM or a synthetic smoke fixture.

The optional vLLM plugin is inert unless SWIFTHEAD_CAPTURE_DIR is set. No
logits are changed and no permanent patch is installed.
"""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path

from .common import dump

_installed = False


def _digest(w):
    h = hashlib.sha256()
    for part in w.detach().split(4096):
        h.update(part.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def register():
    global _installed
    if _installed or not os.getenv('SWIFTHEAD_CAPTURE_DIR'):
        return
    import torch
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    root = Path(os.environ['SWIFTHEAD_CAPTURE_DIR'])
    old = LogitsProcessor._apply_head
    meta = None
    current = None
    part = 0

    @functools.wraps(old)
    @torch.inference_mode()
    def head(self, lm_head, hidden_states, embedding_bias=None):
        nonlocal meta, current, part
        arm = root / 'armed.json'
        if not arm.is_file():
            return old(self, lm_head, hidden_states, embedding_bias)
        req = json.loads(arm.read_text())
        w = lm_head.weight
        if (hidden_states.ndim != 2 or hidden_states.shape[1] != w.shape[1]
                or hidden_states.dtype != torch.float16 or w.dtype != torch.float16
                or getattr(lm_head, 'tp_size', None) != 1 or embedding_bias is not None
                or not isinstance(lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod))
                or getattr(self, 'soft_cap', None) is not None
                or getattr(self, 'scale', 1.) != 1.
                or getattr(self, 'logits_as_input', False)
                or torch.cuda.is_current_stream_capturing()):
            raise RuntimeError('unsupported stock vLLM head capture path')
        if meta is None:
            meta = dict(n=w.shape[0], k=w.shape[1], vocab=w.shape[0],
                        sha256_fp16=_digest(w), dtype=str(w.dtype))
            dump(root / 'head_meta.json', meta)
        if req['index'] != current:
            current = req['index']
            part = 0
        out = old(self, lm_head, hidden_states, embedding_bias)
        if len(hidden_states):
            path = root / f'req_{current:06d}_{part:05d}.pt'
            part += 1
            torch.save(dict(hidden=hidden_states.detach().cpu().contiguous(), request_index=current), path)
        return out

    LogitsProcessor._apply_head = head
    _installed = True


def synthetic(a, model):
    import torch
    from ..assets import load_model
    _, meta = load_model(model, 'cpu')
    a.out.mkdir(parents=True, exist_ok=False)
    dump(a.out / 'head_meta.json', meta)
    gen = torch.Generator().manual_seed(a.seed)
    h = torch.randn(a.rows, meta['k'], generator=gen).half()
    torch.save(dict(hidden=h), a.out / 'hidden.pt')
    dump(a.out / 'manifest.json', dict(kind='swifthead_synthetic_v1', complete=True,
         rows=len(h), files=['hidden.pt'], seed=a.seed, note='Synthetic rows; not model quality evidence.'))


def real(a, model):
    import torch
    from transformers import AutoTokenizer
    from ..assets import load_model
    from .capture_rows import account_request
    _, expected_meta = load_model(model, 'cpu')
    del _
    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    sequences = [tok.encode(p.read_text(encoding='utf-8'), add_special_tokens=False) for p in a.texts]
    if a.json_texts:
        for p in a.json_texts:
            values = json.loads(p.read_text())
            if not isinstance(values, list) or not all(isinstance(x, str) for x in values):
                raise ValueError('JSON input must be an array of strings')
            sequences.extend(tok.encode(x, add_special_tokens=False) for x in values)
    chunks = []
    total = 0
    for seq in sequences:
        for start in range(0, len(seq), a.chunk_tokens):
            ids = seq[start:start+a.chunk_tokens][:max(0, a.rows-total)]
            if len(ids) >= 2:
                chunks.append(ids)
                total += len(ids)
            if total >= a.rows:
                break
        if total >= a.rows:
            break
    if not chunks:
        raise ValueError('no usable text rows')
    a.out.mkdir(parents=True, exist_ok=False)
    root = a.out.absolute()
    manifest = dict(kind='swifthead_hidden_v1', complete=False, files=[], rows=0,
                    requests=[], requested_rows=total,
                    note='Observed prompt-logprob head inputs; independent chunks reset context. No token alignment claim.')
    dump(root / 'manifest.json', manifest)
    os.environ['SWIFTHEAD_CAPTURE_DIR'] = str(root)
    os.environ['VLLM_PLUGINS'] = 'swifthead_capture'
    os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
    try:
        from vllm import LLM, SamplingParams
        register()
        opts = dict(model=str(model), dtype='float16', tensor_parallel_size=1,
                    enforce_eager=True, enable_prefix_caching=False, max_model_len=max(128, max(map(len, chunks))+16),
                    gpu_memory_utilization=a.gpu_memory_utilization, seed=a.seed)
        if a.quantization:
            opts['quantization'] = a.quantization
        llm = LLM(**opts)
        params = SamplingParams(temperature=0., max_tokens=1, prompt_logprobs=1, ignore_eos=True)
        for i, ids in enumerate(chunks):
            dump(root / 'armed.json', dict(index=i))
            try:
                outputs = llm.generate([{'prompt_token_ids': ids}], params, use_tqdm=False)
            finally:
                (root / 'armed.json').unlink(missing_ok=True)
            if len(outputs)!=1 or list(outputs[0].prompt_token_ids)!=ids or len(outputs[0].outputs[0].token_ids)!=1:
                raise RuntimeError('vLLM token count mismatch')
            meta = json.loads((root / 'head_meta.json').read_text())
            if any(meta[k] != expected_meta[k] for k in ('n','k','vocab','sha256_fp16')):
                raise RuntimeError('runtime head does not match checkpoint FP16 head')
            paths = sorted(root.glob(f'req_{i:06d}_*.pt'))
            selected, info = account_request(paths, len(ids), i)
            manifest['files'].extend(p.name for p in selected)
            manifest['rows'] += info['saved_rows']
            manifest['requests'].append(info)
            dump(root / 'manifest.json', manifest)
            print('captured', manifest['rows'], 'rows', flush=True)
        manifest['complete'] = True
        dump(root / 'manifest.json', manifest)
    finally:
        os.environ.pop('SWIFTHEAD_CAPTURE_DIR', None)



def decode(a, model):
    """Collect stock decode rows, excluding the initial prefill sampling row."""
    import torch
    from transformers import AutoTokenizer
    from ..assets import load_model
    from .prompts import prompt_bank
    w, expected = load_model(model, 'cpu'); del w
    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    bank = prompt_bank()
    for p in a.texts:
        bank.append(p.read_text(encoding='utf-8'))
    for p in a.json_texts:
        values = json.loads(p.read_text())
        if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
            raise ValueError('JSON input must be an array of strings')
        bank.extend(values)
    a.out.mkdir(parents=True, exist_ok=False)
    root = a.out.absolute()
    manifest = dict(kind='swifthead_decode_v1', complete=False, files=[], rows=0,
                    requests=[], requested_rows=a.rows, seed=a.seed,
                    note='Stock autoregressive decode rows, first (prefill) sampling row excluded; no calibration.')
    dump(root/'manifest.json', manifest)
    os.environ.update(SWIFTHEAD_CAPTURE_DIR=str(root), VLLM_PLUGINS='swifthead_capture')
    os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
    try:
        from vllm import LLM, SamplingParams
        register()
        opts = dict(model=str(model), dtype='float16', tensor_parallel_size=1,
                    enforce_eager=True, enable_prefix_caching=False,
                    max_model_len=a.chunk_tokens+a.decode_tokens+32,
                    gpu_memory_utilization=a.gpu_memory_utilization, seed=a.seed)
        if a.quantization: opts['quantization'] = a.quantization
        llm = LLM(**opts)
        i = 0
        while manifest['rows'] < a.rows:
            text = bank[i % len(bank)]
            if getattr(tok, 'chat_template', None):
                text = tok.apply_chat_template([{'role':'user','content':text}], tokenize=False, add_generation_prompt=True)
            ids = tok.encode(text, add_special_tokens=False)
            if not ids or len(ids)>a.chunk_tokens:
                raise ValueError('prompt exceeds --chunk-tokens; increase the limit')
            count = min(a.decode_tokens, a.rows-manifest['rows'])+1
            params = SamplingParams(temperature=.7, top_p=.95, seed=a.seed+i,
                                    max_tokens=count, ignore_eos=True)
            dump(root/'armed.json', dict(index=i))
            try:
                outputs = llm.generate([{'prompt_token_ids':ids}], params, use_tqdm=False)
            finally:
                (root/'armed.json').unlink(missing_ok=True)
            if len(outputs)!=1 or len(outputs[0].outputs[0].token_ids)!=count:
                raise RuntimeError('decode output token count mismatch')
            meta = json.loads((root/'head_meta.json').read_text())
            if any(meta[k]!=expected[k] for k in ('n','k','vocab','sha256_fp16')):
                raise RuntimeError('runtime head does not match checkpoint')
            parts = sorted(root.glob(f'req_{i:06d}_*.pt'))
            hs = []
            for path in parts:
                z = torch.load(path, map_location='cpu', weights_only=True)
                h = z['hidden']
                if z['request_index']!=i or h.shape!=(1,expected['k']) or h.dtype!=torch.float16 or not bool(torch.isfinite(h).all()):
                    raise RuntimeError('unexpected decode head invocation; expected single row')
                hs.append(h)
            if len(hs)!=count:
                raise RuntimeError(f'expected {count} head calls, got {len(hs)}; no decode alignment claim')
            path = root/f'decode_{i:06d}.pt'
            torch.save(dict(hidden=torch.cat(hs[1:]),request_index=i),path)
            for p in parts: p.unlink()
            manifest['files'].append(path.name); manifest['rows']+=count-1
            manifest['requests'].append(dict(index=i, prompt_index=i%len(bank), generated_tokens=count, saved_decode_rows=count-1))
            dump(root/'manifest.json',manifest)
            print('captured',manifest['rows'],'decode rows',flush=True)
            i+=1
        manifest['complete']=True;dump(root/'manifest.json',manifest)
    finally:
        os.environ.pop('SWIFTHEAD_CAPTURE_DIR',None)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--texts', type=Path, nargs='+', default=[])
    p.add_argument('--json-texts', type=Path, nargs='+', default=[])
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--synthetic', action='store_true')
    modes.add_argument('--prompts', action='store_true', help='Built-in prompts, capture real autoregressive decode rows')
    p.add_argument('--decode-tokens', type=int, default=64)
    p.add_argument('--rows', type=int, default=2048)
    p.add_argument('--chunk-tokens', type=int, default=512)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--quantization', help='Optional vLLM quantization backend override')
    p.add_argument('--gpu-memory-utilization', type=float, default=.85)
    a = p.parse_args()
    if a.rows < 2 or a.chunk_tokens < 2 or a.decode_tokens<1 or (not (a.synthetic or a.prompts) and not (a.texts or a.json_texts)):
        p.error('provide valid rows and text sources, or --synthetic')
    from ..assets import resolve_model
    model = resolve_model(a.model)
    (synthetic if a.synthetic else decode if a.prompts else real)(a, model)


if __name__ == '__main__':
    main()
