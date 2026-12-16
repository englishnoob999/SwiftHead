"""Small reproducible generation tasks, independent of weight preparation."""
import re, random
from fractions import Fraction

DATASETS = {
    'gsm8k': ('openai/gsm8k', 'main', 'test'),
    'math500': ('HuggingFaceH4/MATH-500', None, 'test'),
    'mmlu-pro': ('TIGER-Lab/MMLU-Pro', None, 'test'),
}


def boxed(text):
    """Last complete balanced LaTeX boxed answer, including nested braces."""
    out=None
    for match in re.finditer(r'\\boxed\s*\{',text):
        start=match.end(); depth=1
        for i in range(start,len(text)):
            if text[i]=='{':depth+=1
            elif text[i]=='}':depth-=1
            if depth==0:out=text[start:i];break
    return out


def extract(task,text):
    if task=='gsm8k':
        marker=re.findall(r'####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?(?:/\d+)?)',text)
        if marker:return marker[-1]
        b=boxed(text)
        if b is not None:return b
        m=re.findall(r'(?:final answer|answer)\s*[:=]\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?)',text,re.I)
        return m[-1] if m else None
    if task=='math500':
        b=boxed(text)
        if b is not None:return b
        m=re.findall(r'(?:final answer|answer)\s*[:=]\s*([^\n]+)',text,re.I)
        return m[-1] if m else None
    if task=='mmlu-pro':
        m=re.findall(r'(?:final answer|answer)\s*[:=]\s*\(?([A-J])\b',text,re.I)
        if m:return m[-1].upper()
        b=boxed(text)
        if b and re.fullmatch('[A-Ja-j]',b.strip()):return b.strip().upper()
        if re.fullmatch(r'\s*\(?[A-Ja-j]\)?[.\s]*',text):return re.search('[A-Ja-j]',text).group().upper()
        return None
    raise ValueError(task)


def normalize(value):
    if value is None:return None
    s=str(value).strip().replace('$','').replace('\\left','').replace('\\right','').replace('\\,','').replace('\\!','')
    s=s.replace('\\dfrac','\\frac').replace('\\tfrac','\\frac')
    s=re.sub(r'\s+','',s);s=s.rstrip('.')
    s=re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))','',s)
    s=re.sub(r'^\\frac\{([-+]?\d+)\}\{([-+]?\d+)\}$',r'\1/\2',s)
    try:return str(Fraction(s))
    except (ValueError,ZeroDivisionError):return s


def score(task,text,gold):
    pred=extract(task,text)
    return pred, pred is not None and normalize(pred)==normalize(gold)


def format_row(task,row,index):
    if task=='gsm8k':
        prompt=row['question']+'\nSolve the problem. End with a line of the form #### <numeric answer>.'
        gold=extract(task,row['answer'])
    elif task=='math500':
        prompt=row['problem']+'\nSolve the problem. Put the final answer in \\boxed{...}.'
        gold=row['answer']
    else:
        options=row['options']; letters='ABCDEFGHIJ'
        if not 2<=len(options)<=10:raise ValueError('unsupported option count')
        prompt=row['question']+'\n'+'\n'.join(f'{letters[i]}. {v}' for i,v in enumerate(options))+'\nChoose the best option. End with Final answer: <letter>.'
        gold=row['answer']
        if gold not in letters[:len(options)]:raise ValueError('invalid choice label')
    if gold is None:raise ValueError(f'missing reference answer: {task} {index}')
    return dict(index=index,task=task,prompt=prompt,gold=str(gold))


def load_tasks(task,limit,seed,offline=False):
    from datasets import load_dataset, DownloadConfig
    name,config,split=DATASETS[task]
    kwargs=dict(split=split,download_config=DownloadConfig(local_files_only=offline))
    ds=load_dataset(name,config,**kwargs) if config else load_dataset(name,**kwargs)
    ids=list(range(len(ds)));random.Random(seed).shuffle(ids)
    if limit>0:ids=ids[:limit]
    return [format_row(task,ds[i],i) for i in ids]
