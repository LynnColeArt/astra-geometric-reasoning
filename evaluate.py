"""Frozen binary LM and separate MLP readouts. Never feed a test proof."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from batches import pack
from common import rows,guard,digest
from corpus import answers,encode
from reasoner import GPT
from probe import diagnose

SPLITS = ('primary','matched','depth','language','dev','legacy')


def records(split):
    if split=='legacy':
        return [dict(r,group='old-'+r['group'],split=split) for r in rows('../astra/primary.jsonl')]
    return list(rows(split+'.jsonl'))


def inputs(data):
    # No labels, proof paths, or earlier replies enter the model input.
    return [(encode(r['prompt']+'\n'),[],0) for r in data]


@torch.no_grad()
def evaluate(name):
    root = Path(name)
    checkpoint = root/'final.safetensors'
    rev = hashlib.file_digest(checkpoint.open('rb'),'sha256').hexdigest()
    torch.cuda.set_per_process_memory_fraction(.14)
    model = GPT()
    model.load_state_dict(load_file(checkpoint))
    model.cuda().eval()
    k = 0 if name.startswith('A') else 4
    labels = torch.tensor(answers,device='cuda')

    def infer(x):
        with torch.autocast('cuda',torch.bfloat16):
            h,_,z,_ = model(*x[:4],k)
            logits = F.linear(h,model.wte.weight).float()
            lm = logits[:,labels]
            aux = model.aux(h).float()
        res = torch.stack((lm[:,1]-lm[:,0],aux[:,1]-aux[:,0],logits.argmax(-1)),1)
        return res.cpu().tolist(),z if k else h

    warm = inputs(records('dev')[:32])
    infer(pack(warm[:1],k))
    latency = []
    for item in warm:
        start = time.perf_counter()
        infer(pack([item],k))
        latency.append(time.perf_counter()-start)
    torch.cuda.reset_peak_memory_stats()
    elapsed = {}
    available = []
    with (root/'predictions.jsonl').open('x') as f:
        for split in SPLITS:
            data = records(split)
            encoded = inputs(data)
            t = time.perf_counter()
            states = []
            for i in range(0,len(data),64):
                available.append(guard())
                chunk = encoded[i:i+64]
                tick = time.perf_counter()
                result,z = infer(pack(chunk,k))
                duration = time.perf_counter()-tick
                if split=='primary':
                    states.append(z.float().cpu())
                for r,item,(gap,aux,top) in zip(data[i:i+64],chunk,result,strict=True):
                    record = {key:r[key] for key in ('split','depth','template','group','variant','gold')}
                    record.update(run=name,revision=rev,mode='lm',prompt_hash=digest(r['prompt']),
                                  tokens=len(item[0])+1+k,pred=str(gap>0),margin=gap,
                                  valid=True,top_token=int(top),batch_seconds=duration,
                                  batch=len(chunk),intervention=None,generated=1)
                    if k:
                        record.update(mlp=str(aux>0),aux_margin=aux)
                    print(json.dumps(record,allow_nan=False),file=f)
            elapsed[split] = time.perf_counter()-t
            print(name,split,elapsed[split],flush=True)
            if split=='primary':
                primary = data,torch.cat(states).numpy()
    perf = dict(seconds=elapsed,minimum_available_kib=min(available),
                peak_bytes=torch.cuda.max_memory_allocated(),median=float(np.median(latency)),
                p95=float(np.quantile(latency,.95)),checkpoint=rev)
    (root/'timing.json').write_text(json.dumps(perf)+'\n')
    # Probes are descriptive and do not select any weights or configurations.
    fit = [r for r in rows('train.jsonl') if not r['clean']][:4000]
    x = inputs(fit)
    zs = []
    for i in range(0,len(x),64):
        guard()
        zs.append(infer(pack(x[i:i+64],k))[1].float().cpu())
    result = diagnose(fit,torch.cat(zs).numpy(),*primary)
    (root/'probe.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    evaluate(sys.argv[1])
