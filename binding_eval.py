"""Greedy FP32 rollout. The only inputs to the main run are question strings."""
from pathlib import Path
import json
import sys
import time
from safetensors.torch import load_file
import torch
from batches import pack
from binding_data import example
from common import rows,digest,guard
from corpus import answers,enc
from decoding import generate
from intervene import intervene
from reasoner import GPT

TESTS = ('primary','matched','same','depth','language','dev')


@torch.no_grad()
def evaluate(arm,seed):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.14)
    folder = Path(f'{arm}-{seed}')
    model = GPT()
    model.load_state_dict(load_file(folder/'final.safetensors'))
    model.cuda().eval()
    start = time.monotonic()
    with (folder/'predictions.jsonl').open('x') as f:
        for split in TESTS:
            data = list(rows(split+'.jsonl'))
            for i in range(0,len(data),64):
                guard()
                part = data[i:i+64]
                tick = time.monotonic()
                results = list(generate(model,[r['prompt'] for r in part],0,32,mixed=False))
                elapsed = time.monotonic()-tick
                for r,(ids,gap) in zip(part,results,strict=True):
                    out = {key:r[key] for key in ('split','depth','group','variant','template','gold','query_first')}
                    out.update(prompt_hash=digest(r['prompt']),run=folder.name,
                               pred=str(gap>0) if gap is not None else 'invalid',margin=gap,
                               generated=enc.decode(ids),token_ids=ids,seconds=elapsed,batch=len(part))
                    print(json.dumps(out,allow_nan=False),file=f)
            f.flush()
            print(folder,split,time.monotonic()-start,flush=True)
    # Separate positive control: answer after the complete verified category sequence.
    primary = list(rows('primary.jsonl'))
    with (folder/'readout.jsonl').open('x') as f:
        for i in range(0,len(primary),64):
            guard()
            chunk = primary[i:i+64]
            inputs = []
            for r in chunk:
                pre,steps,_ = example(r)
                inputs.append((pre,steps[int(arm=='TR'):],0))
            batch = pack(inputs,0,True)
            h = model(*batch[:4],0)[0]
            logits = torch.nn.functional.linear(h,model.wte.weight[answers])
            gaps = (logits[:,1]-logits[:,0]).tolist()
            for r,gap in zip(chunk,gaps,strict=True):
                print(json.dumps(dict(group=r['group'],variant=r['variant'],gold=r['gold'],
                                      pred=str(gap>0),margin=gap)),file=f)
    # Prefix the true or alternative root. No later step or label is given.
    with (folder/'interventions.jsonl').open('x') as f:
        for inverse in (False,True):
            for record in intervene(model,primary,0,inverse):
                print(json.dumps(record,allow_nan=False),file=f)
    print('finished',folder,time.monotonic()-start,flush=True)


if __name__=='__main__':
    evaluate(sys.argv[1],int(sys.argv[2]))
