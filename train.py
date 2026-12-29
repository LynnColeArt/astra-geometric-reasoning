"""One locked arm and seed. Capture only a microbatch forward and backward."""
import gc
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from batches import examples,order,pack
from corpus import answers
from common import guard,digest
from reasoner import GPT,geometry


def schedule(step):
    scale = step/50 if step<=50 else (1+math.cos(math.pi*(step-50)/950))/2
    return 3e-5*scale


def micro(model,batch,k,arm,ids):
    prompt,pad,tail,end,y = batch
    with torch.autocast('cuda',torch.bfloat16):
        h,proof,z,_ = model(prompt,pad,tail,end,k)
        logits = F.linear(h,model.wte.weight).float()
        ans = F.cross_entropy(logits,ids[y])
        zero = ans.new_zeros(())
        text = aux = inv = hinge = gi = gh = zero
        if arm!='A':
            aux = F.cross_entropy(model.aux(h).float(),y)
            if proof.size(1):
                lm = F.linear(proof,model.wte.weight).float().flatten(0,1)
                keep = torch.arange(proof.size(1),device='cuda')[None,:]<end[:,None]
                target = tail[:,:-1].masked_fill(~keep,-100).flatten()
                text = F.cross_entropy(lm,target,reduction='sum')/keep.sum().clamp_min(1)
        if k and arm in ('E','F'):
            inv,hinge = geometry(z,y,arm=='F')
            gi,gh = [torch.autograd.grad(v,z,retain_graph=True)[0].norm() for v in (inv,hinge)]
        total = ans+text+0.5*aux+0.1*(inv+hinge)
    (total/4).backward()
    acc = (logits[:,ids].argmax(-1)==y).float().mean()
    return torch.stack((total,ans,text,aux,inv,hinge,gi,gh,acc,end.sum())).detach()


def capture(model,inputs,k,arm,ids,objective=micro):
    static = tuple(x[:8].clone() for x in inputs)
    # Allocate persistent gradient buffers before capture. Replay accumulates into them.
    for _ in range(3):
        model.zero_grad(set_to_none=False)
        objective(model,static,k,arm,ids)
    baseline = model.h[0].attn.c_attn.weight.grad.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        metrics = objective(model,static,k,arm,ids)
    model.zero_grad(set_to_none=False)
    graph.replay()
    check = model.h[0].attn.c_attn.weight.grad
    assert baseline.norm()>0 and (baseline-check).norm()/baseline.norm()<0.05
    graph.replay()
    assert (2*baseline-check).norm()/baseline.norm()<0.1
    model.zero_grad(set_to_none=False)

    def run(i):
        for src,dst in zip(inputs,static):
            dst.copy_(src[i:i+8])
        graph.replay()
        return metrics.clone()
    return run


def train(arm,seed):
    assert arm in ('A','D','E','F') and seed in (1701,6019,23887)
    root = Path(f'{arm}-{seed}')
    root.mkdir(exist_ok=False)
    torch.manual_seed(seed)
    torch.cuda.set_per_process_memory_fraction(0.14)
    model = GPT().cuda()
    if arm=='A':
        model.aux.requires_grad_(False)
    params = [x for x in model.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(params,lr=3e-5,weight_decay=.01,fused=True)
    ids = torch.tensor(answers,device='cuda')
    data = examples('train.jsonl')
    pairs = order(data,seed)
    print('order',digest(json.dumps(pairs)),flush=True)
    start = time.monotonic()
    with (root/'curve.jsonl').open('x') as log:
        for stage in range(5):
            k = 0 if arm=='A' else stage
            chunk = [data[i] for pair in pairs[800*stage:800*(stage+1)] for i in pair]
            inputs = pack(chunk,k,proof=arm!='A',width=128)
            run = capture(model,inputs,k,arm,ids)
            print('stage',stage,'allocated',torch.cuda.memory_allocated(),flush=True)
            for j in range(200):
                step = stage*200+j+1
                available = guard()
                opt.zero_grad(set_to_none=False)
                metrics = torch.stack([run(j*32+8*m) for m in range(4)]).mean(0)
                norm = torch.nn.utils.clip_grad_norm_(params,1.,foreach=True)
                lr = schedule(step)
                opt.param_groups[0]['lr'] = lr
                opt.step()
                values = metrics.tolist()
                assert all(map(math.isfinite,values)) and math.isfinite(norm.item())
                stats = dict(zip(['loss','answer','text','mlp','invariance','hinge',
                                  'grad_inv_z','grad_hinge_z','accuracy','proof_tokens'],values))
                stats['proof_tokens'] = int(stats['proof_tokens']*4)
                stats.update(step=step,k=k,lr=lr,grad_norm=norm.item(),answer_tokens=32,
                             passes=4*(1+k),elapsed=time.monotonic()-start,available_kib=available,
                             peak_bytes=torch.cuda.max_memory_allocated())
                print(json.dumps(stats),file=log,flush=True)
                if step%50==0 or step==1:
                    print(step,stats['elapsed'],stats['loss'],stats['accuracy'],flush=True)
            del run, inputs
            gc.collect()
            torch.cuda.empty_cache()
    save_file(model.state_dict(),root/'final.safetensors')
    print('finished',arm,seed,time.monotonic()-start)


if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        train(sys.argv[1],int(sys.argv[2]))
