"""Free-running rollout. Evaluate generated intermediate text before answer scoring."""
from pathlib import Path
import hashlib
import json
import sys
import time
import torch
from safetensors.torch import load_file
from common import rows,guard,digest
from corpus import enc,encode
from decoding import generate
from reasoner import GPT
from puzzles import parse
from deductions import example

SPLITS = ('primary','matched','depth','language')


def grade(r,other,k,ids,gap):
    tail = example(r)[1][k:]
    first = None
    if tail:
        text = enc.decode(ids)
        edges,_,_,_ = parse(r['prompt'],r['style'])
        valid = [b for a,b,s in edges if a==r['proof'][k] and s==0]
        if ids[:len(tail[0])]==tail[0]:
            first = 'correct'
        elif any(text.startswith(' '+v+'.') for v in valid):
            first = 'dead_end'
        elif text.startswith(' '+other['proof'][k+1]+'.'):
            first = 'opposite'
        else:
            first = 'other'
    return dict(first=first,exact=gap is not None and ids==sum(tail,[]),
                pred=str(gap>0) if gap is not None else 'invalid',
                valid=gap is not None,margin=gap,generated=enc.decode(ids),token_ids=ids)


@torch.no_grad()
def assess(name):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.14)
    root = Path(name)
    checkpoint = root/'final.safetensors'
    revision = hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest()
    model = GPT()
    model.load_state_dict(load_file(checkpoint))
    model.cuda().eval()
    k = list(rows(root/'gate.jsonl'))[-1]['k']
    start = time.monotonic()
    with (root/'responses.jsonl').open('x') as f:
        for split in SPLITS:
            data = list(rows(split+'.jsonl'))
            # Shared k=0 test is a diagnostic when the checkpoint has moved past k=0.
            modes = [('trained',k,32)]
            if split=='primary' and k:
                modes.append(('first_only',0,4))
            for mode,n,cap in modes:
                for i in range(0,len(data),64):
                    guard()
                    chunk = data[i:i+64]
                    tick = time.monotonic()
                    output = list(generate(model,[r['prompt'] for r in chunk],n,cap,mixed=False))
                    seconds = time.monotonic()-tick
                    for j,(r,(ids,gap)) in enumerate(zip(chunk,output,strict=True)):
                        other = chunk[j^1]
                        assert other['group']==r['group'] and other['gold']!=r['gold']
                        meta = {a:r[a] for a in ('split','group','variant','depth','template','gold','branch_at_start')}
                        rec = grade(r,other,n,ids,gap)
                        rec.update(meta,run=name,revision=revision,mode=mode,k=n,batch=len(chunk),
                                   seconds=seconds,prompt_hash=digest(r['prompt']),tokens=len(encode(r['prompt']+'\n')))
                        print(json.dumps(rec,allow_nan=False),file=f)
                f.flush()
                print(name,split,mode,n,time.monotonic()-start,flush=True)


if __name__=='__main__':
    assess(sys.argv[1])
