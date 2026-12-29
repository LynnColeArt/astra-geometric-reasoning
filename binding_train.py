"""Train with distinct start, path, stop and answer targets, all visible."""
import json
import math
from pathlib import Path
import sys
import time
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from batches import pack,order
from binding_data import example
from common import digest,guard,rows
from corpus import answers
from decoding import project
from reasoner import GPT
from train import capture,schedule

ARMS = ('BTR','TR')
KEYS = ('loss','binding','traversal','stop','readout','aux','teacher_accuracy',
        'binding_tokens','traversal_tokens')


def prepare(items,arm):
    parts = [(p,steps[int(arm=='TR'):],y) for p,steps,y in items]
    starts = [len(steps[0]) if arm=='BTR' else 0 for _,steps,_ in items]
    return (*pack(parts,0,True,128),torch.tensor(starts,device='cuda'))


def masks(width,start,end):
    ix = torch.arange(width,device=end.device)[None,:]
    return ix<start[:,None],(ix>=start[:,None]) & (ix<end[:,None]),ix==end[:,None]


def objective(model,batch,k,arm,ids):
    prompt,pad,tail,end,y,start = batch
    with torch.autocast('cuda',torch.bfloat16):
        h,states,_,_ = model(prompt,pad,tail,end,0,include_stop=True)
        aux = model.aux(h).float()
    logits = project(h,model)
    lm = project(states,model)
    ce = F.cross_entropy(lm.transpose(1,2),tail,reduction='none')
    bind,walk,stop = masks(tail.size(1),start,end)
    def mean(mask):
        return (ce*mask).sum()/mask.sum().clamp_min(1)
    b,t,s = mean(bind),mean(walk),mean(stop)
    r = F.cross_entropy(logits,ids[y])
    a = F.cross_entropy(aux,y)
    loss = b+t+0.25*s+r+0.5*a
    (loss/4).backward()
    accuracy = (logits[:,ids].argmax(-1)==y).float().mean()
    return torch.stack((loss,b,t,s,r,a,accuracy,bind.sum(),walk.sum())).detach()


def train(arm,seed):
    assert arm in ARMS and seed in (1701,6019,23887)
    root = Path(f'{arm}-{seed}')
    root.mkdir()
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('highest')
    assert not torch.backends.cuda.matmul.allow_tf32
    torch.cuda.set_per_process_memory_fraction(.14)
    model = GPT().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01,fused=True)
    ids = torch.tensor(answers,device='cuda')
    data = [example(r) for r in rows('train.jsonl')]
    pairs = order(data,seed)
    print('order',digest(json.dumps(pairs)),flush=True)
    start = time.monotonic()
    inputs = prepare([data[i] for pair in pairs for i in pair],arm)
    replay = capture(model,inputs,0,arm,ids,objective)
    with (root/'curve.jsonl').open('x') as f:
        for step in range(1,1001):
            mem = guard()
            opt.zero_grad(set_to_none=False)
            metrics = torch.stack([replay((step-1)*32+8*m) for m in range(4)]).mean(0)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
            opt.param_groups[0]['lr'] = schedule(step)
            opt.step()
            stats = dict(zip(KEYS,metrics.tolist(),strict=True))
            for key in ('binding_tokens','traversal_tokens'):
                stats[key]=int(stats[key]*4)
            stats.update(step=step,lr=schedule(step),grad=norm.item(),available_kib=mem,
                         peak_bytes=torch.cuda.max_memory_allocated(),elapsed=time.monotonic()-start)
            assert all(map(math.isfinite,stats.values()))
            print(json.dumps(stats),file=f,flush=True)
            if step%100==0 or step==1:
                print(step,stats['elapsed'],stats['loss'],stats['teacher_accuracy'],flush=True)
    save_file(model.state_dict(),root/'final.safetensors')
    print('finished',arm,seed,time.monotonic()-start)


if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        train(sys.argv[1],int(sys.argv[2]))
