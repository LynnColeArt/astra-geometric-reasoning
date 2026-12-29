"""Autoregressive generation. Only prompt tokens enter the decoder."""
import torch
import torch.nn.functional as F
from common import guard
from corpus import encode,answers
from batches import pack,DELIMITER

STOP = DELIMITER[0]


def project(h,model):
    with torch.autocast('cuda',enabled=False):
        assert model.wte.weight.dtype==torch.float32
        logits = F.linear(h.float(),model.wte.weight)
        assert logits.dtype==torch.float32
        return logits


@torch.no_grad()
def generate(model,prompts,k,limit,mixed=True,prefill=None):
    """Greedy proof through Answer, then binary readout. No gold length or category."""
    prefixes = prefill if prefill is not None else [[] for _ in prompts]
    batch = [(encode(s+'\n')+p,[],0) for s,p in zip(prompts,prefixes,strict=True)]
    tokens,pad,*_ = pack(batch,0)
    b,p = tokens.shape
    t = torch.arange(p+k+limit+1,device='cuda')
    pos = (t[None,:]-pad[:,None]).clamp_min(0)
    mask = (t[None,:]>=pad[:,None])[:,None,None,:]
    causal = mask[:,:,:,:p] & (t[:p,None]>=t[None,:p])[None,None]
    with torch.autocast('cuda',torch.bfloat16,enabled=mixed):
        x = model.wte(tokens)+model.wpe(pos[:,:p])
        h,cache = model.run(x,causal,None)
        def advance(x,n,cache):
            return model.run(x+model.wpe(pos[:,n:n+1]),mask[:,:,:,:n+1],cache)
        for i in range(k):
            h,cache = advance(h[:,-1:],p+i,cache)
        done = torch.zeros(b,dtype=torch.bool,device='cuda')
        gap = torch.zeros(b,device='cuda')
        emitted = []
        for i in range(limit):
            out = project(h[:,-1],model).argmax(-1)
            emitted.append(out)
            h,cache = advance(model.wte(out[:,None]),p+k+i,cache)
            new = (out==STOP)&~done
            with torch.autocast('cuda',enabled=False):
                scores = F.linear(h[:,-1].float(),model.wte.weight[answers])
            gap = torch.where(new,scores[:,1]-scores[:,0],gap)
            done |= new
            if done.all():
                break
    for ids,diff in zip(torch.stack(emitted,1).tolist(),gap.tolist()):
        if STOP in ids:
            yield ids[:ids.index(STOP)],diff
        else:
            yield ids,None


def check_gate(model,data,k):
    eligible = [r for r in data if r['depth']>k+1]
    correct = {}
    for i in range(0,len(eligible),64):
        guard()
        chunk = eligible[i:i+64]
        outputs = generate(model,[r['prompt'] for r in chunk],k,4,mixed=False)
        for r,(tokens,_) in zip(chunk,outputs,strict=True):
            target = encode(' '+r['proof'][k+1]+'.')
            correct.setdefault(r['depth'],[]).append(tokens[:len(target)]==target)
    depths = {d:sum(xs)/len(xs) for d,xs in correct.items()}
    quartets = [all(xs[i:i+4]) for xs in correct.values() for i in range(0,len(xs),4)]
    if not quartets:
        return dict(passed=False,eligible=0)
    rate = sum(quartets)/len(quartets)
    return dict(depths=depths,quartets=rate,eligible=len(quartets),
                passed=min(depths.values())>=.9 and rate>=.8)
