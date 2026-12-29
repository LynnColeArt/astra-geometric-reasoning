"""Matched time-based and performance-based proof removal."""
import gc
import json
import math
from pathlib import Path
import sys
import time
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from common import guard,rows,digest
from batches import order,pack
from corpus import answers
from deductions import example
from decoding import check_gate,project
from reasoner import GPT
from train import capture,schedule


def objective(model,batch,k,arm,ids):
    prompt,pad,tail,end,y = batch
    with torch.autocast('cuda',torch.bfloat16):
        h,proof,_,_ = model(prompt,pad,tail,end,k,include_stop=True)
        aux = model.aux(h).float()
    logits = project(h,model)
    ans = F.cross_entropy(logits,ids[y])
    lm = project(proof,model)
    keep = torch.arange(tail.size(1),device='cuda')[None,:]<=end[:,None]
    target = tail.masked_fill(~keep,-100)
    text = F.cross_entropy(lm.flatten(0,1),target.flatten())
    mlp = F.cross_entropy(aux,y)
    loss = ans+text+.5*mlp
    (loss/4).backward()
    acc = (logits[:,ids].argmax(-1)==y).float().mean()
    return torch.stack([loss,ans,text,mlp,acc,end.sum()]).detach()


def run(arm,seed):
    assert arm in ('gated','fixed') and seed in (1701,6019,23887)
    path = Path(f'{arm}-{seed}')
    path.mkdir()
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('highest')
    assert not torch.backends.cuda.matmul.allow_tf32
    torch.cuda.set_per_process_memory_fraction(.14)
    model = GPT().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01,fused=True)
    ids = torch.tensor(answers,device='cuda')
    # Keep depth for grouping. The empty final entry never supplies the sign.
    data = [example(r) for r in rows('train.jsonl')]
    pairs = order([(p,steps+[[]],y) for p,steps,y in data],seed)
    print('order',digest(json.dumps(pairs)),flush=True)
    gate = list(rows('gate.jsonl'))
    k = 0
    start = time.monotonic()
    with (path/'curve.jsonl').open('x') as f, (path/'gate.jsonl').open('x') as g:
        for stage in range(4):
            group = [data[i] for pair in pairs[stage*1000:(stage+1)*1000] for i in pair]
            # Hide exactly k leading categories, never more than available.
            inputs = pack([(p,steps[k:],y) for p,steps,y in group],0,True,128)
            replay = capture(model,inputs,k,arm,ids,objective)
            for j in range(250):
                step = stage*250+j+1
                mem = guard()
                opt.zero_grad(set_to_none=False)
                metrics = torch.stack([replay(j*32+8*m) for m in range(4)]).mean(0)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=True)
                opt.param_groups[0]['lr'] = schedule(step)
                opt.step()
                vals = metrics.tolist()
                assert all(map(math.isfinite,vals)) and math.isfinite(norm.item())
                stats = dict(zip(['loss','answer','text','mlp','teacher_accuracy','proof_tokens'],vals))
                stats['proof_tokens'] = int(stats['proof_tokens']*4)
                stats.update(step=step,k=k,lr=schedule(step),grad=norm.item(),available_kib=mem,
                             peak_bytes=torch.cuda.max_memory_allocated(),elapsed=time.monotonic()-start)
                print(json.dumps(stats),file=f,flush=True)
                if step%100==0 or step==1:
                    print(step,stats['elapsed'],stats['loss'],stats['teacher_accuracy'],flush=True)
            del replay,inputs
            gc.collect()
            torch.cuda.empty_cache()
            score = check_gate(model,gate,k)
            score.update(step=step,k=k,advance=stage<3 and (arm=='fixed' or score['passed']))
            print(json.dumps(score),file=g,flush=True)
            print(score,flush=True)
            if score['advance']:
                k += 1
    save_file(model.state_dict(),path/'final.safetensors')
    print('finished',arm,seed,k,time.monotonic()-start)


if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        run(sys.argv[1],int(sys.argv[2]))
