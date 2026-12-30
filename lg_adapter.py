"""Use Looking Glass Trace, intervention manager and tables on the Astra GPT-2 blocks."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file
from common import rows,guard
from corpus import encode,answers
from reasoner import GPT

ROOT = Path('../astra-binding')
if "ASTRA_LOOKING_GLASS" in os.environ:
    LG = Path(os.environ["ASTRA_LOOKING_GLASS"]).expanduser().resolve() / "probe.py"
else:
    LG = next((Path.home()/'projects/third-party-tools').glob('looking-glass.*/probe.py'))
assert sha256(LG.read_bytes()).hexdigest()=='4a94e8580d14c47c2fb6f25d582fc182e6855239e3eabdbccff4af2ff8fc83fa'
sys.path.insert(0,str(LG.parent))
if "ASTRA_LOOKING_GLASS" not in os.environ:
    sys.path.extend(map(str, (Path.home()/'projects/qwen-experiment-3/.venv/lib').glob('python*/site-packages')))
import probe
assert Path(probe.__file__).resolve()==LG.resolve()
SEEDS = (1701,6019,23887)
NAMES = [f'{arm}-{s}' for s in SEEDS for arm in ('BTR','TR')]
HEADS = [(i,h) for i in range(12) for h in range(12)]
MLPS = [(i,12) for i in range(12)]


def model_for(name):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.14)
    model = GPT()
    model.load_state_dict(load_file(ROOT/name/'final.safetensors'))
    return model.eval().cuda()


def examples(split,arm):
    """Paired rows, adjacent donor and recipient. Vary which fact is first."""
    data = list(rows(ROOT/(split+'.jsonl')))
    cases = []
    for i in range(0,len(data),4):
        j = i+2*((i//4//2)%2)
        pair = data[j:j+2]
        pre = [encode(r['prompt']+'\n') for r in pair]
        roots = [encode(' '+r['proof'][0]+'.') for r in pair]
        nxt = [encode(' '+r['proof'][1]+'.') for r in pair]
        if any(len(a)!=len(b) or a==b for a,b in (pre,roots,nxt)):
            continue
        if roots[0][0]==roots[1][0] or nxt[0][0]==nxt[1][0]:
            continue
        # Full name pair shares the same facts. Root donor may conflict with query.
        anchor = (i//4)%2
        for v,r in enumerate(pair):
            assert r['gold']!=pair[v^1]['gold']
            cases.append(dict(group=r['group'],template=r['template'],variant=r['variant'],
                depth=r['depth'],proof=r['proof'],gold=r['gold'],order=r['query_first'],B=(pre[v],roots[v] if arm=='BTR' else nxt[v]),
                T=(pre[anchor]+roots[v],nxt[v]),correct_root=(v==anchor)))
    return cases


def inputs(cases,task,suffix=10):
    ids,targets = zip(*(r[task] for r in cases))
    n = max(map(len,ids))
    pad = torch.tensor([n-len(s) for s in ids],device='cuda')
    tokens = torch.tensor([[0]*(n-len(s))+s for s in ids],device='cuda')
    if suffix is not None:
        assert torch.equal(tokens[::2,:-suffix],tokens[1::2,:-suffix])
    t = torch.arange(n,device='cuda')
    mask = (t[None,:]>=pad[:,None])[:,None,None,:] & (t[:,None]>=t[None,:])[None,None,:,:]
    pos = (t[None,:]-pad[:,None]).clamp_min(0)
    goal = torch.tensor([s[0] for s in targets],device='cuda')
    return tokens,pos,mask,goal


class Surface:
    """Adapter to Looking Glass's block and projection interface."""
    def __init__(self,model):
        self.model = model
        self.named_modules = model.named_modules
        blocks = [SimpleNamespace(attn=SimpleNamespace(qkv=b.attn.c_attn,proj=b.attn.c_proj))
                  for b in model.h]
        self.pretrained = SimpleNamespace(blocks=blocks)

    def __call__(self,args):
        h,self.cache = self.model.run(*args)
        return h


class Trace(probe.Trace):
    """Verify masked causal attention, including rows with only left padding."""
    def __init__(self,net,mask):
        super().__init__(net,None,None,False)
        self.mask = mask

    def attention(self,i):
        def hook(module,args,out):
            b,t,_ = out.shape
            q,k,v = out.view(b,t,3,12,64).permute(2,0,3,1,4).unbind()
            logits = ((q/8)@k.transpose(-1,-2)).masked_fill(~self.mask,-torch.inf)
            a = logits.softmax(-1).nan_to_num()
            self.expected = (a@v).transpose(1,2).reshape(b,t,-1)
            self.rows[i] = a[:,:,-1].clone()
        return hook


def validate(model,cases):
    net = Surface(model)
    ids,pos,mask,goal = inputs(cases,'B')
    x = model.wte(ids)+model.wpe(pos)
    ref = net((x,mask,None))
    with Trace(net,mask) as trace:
        y = net((x,mask,None))
    torch.testing.assert_close(y,ref,rtol=0,atol=0)
    errors = torch.stack(trace.errors).tolist()
    assert len(errors)==12 and max(errors)<.001
    return dict(modules=len(trace.layers),projection_errors=errors)


def paired(x):
    return x.view(-1,2,*x.shape[1:]).flip(1).flatten(0,1)


class Trial:
    """Preserve the common causal prefix. Patch only the recomputed suffix."""
    def __init__(self,model,cases,task):
        self.net = Surface(model)
        self.task = task
        self.cases = cases
        n = 10 if task=='B' else 3
        ids,pos,mask,goal = inputs(cases,task,n)
        x = model.wte(ids)+model.wpe(pos)
        full = self.net((x,mask,None))
        _,past = model.run(x[:,:-n],mask[:,:,:-n,:-n],None)
        self.args = (x[:,-n:],mask[:,:,-n:],past)
        self.source = {}
        handles = []
        for i,block in enumerate(model.h):
            def heads(m,a,i=i):
                self.source[i] = a[0].clone().view(len(cases),n,12,64)
            def mlp(m,a,o,i=i):
                self.source[i,12] = o.clone()
            handles.append(block.attn.c_proj.register_forward_pre_hook(heads))
            handles.append(block.mlp.register_forward_hook(mlp))
        try:
            raw = self.net(self.args)
        finally:
            for h in handles:
                h.remove()
        self.contrast = model.wte.weight[goal]-model.wte.weight[paired(goal)]
        self.base = self.margin(raw)
        self.error = (self.base-self.margin(full)).abs().max().item()
        assert self.error<.01 and torch.equal(self.base>0,self.margin(full)>0)
        self.donor = {k:paired(v) for k,v in self.source.items()}

    def margin(self,h):
        return (h[:,-1]*self.contrast).sum(-1)

    def run(self,selected,mode='swap',position=None):
        layers = sorted({i for i,h in selected if h<12})
        handles = []
        def change(x,i,heads=None):
            out = x.clone()
            s = slice(None) if position is None else position
            index = (slice(None),s) if heads is None else (slice(None),s,heads)
            if mode=='zero':
                out[index] = 0
            else:
                src = self.source if mode=='identity' else self.donor
                out[index] = src[i][index]
            return out
        def factory(i,*_):
            heads = [h for j,h in selected if i==j and h<12]
            def apply(module,args):
                x = args[0]
                return (change(x.view(*x.shape[:2],12,64),i,heads).reshape_as(x),)
            return None,apply
        for i,h in selected:
            if h==12:
                def mlp(module,args,out,i=i):
                    return change(out,(i,12))
                handles.append(self.net.model.h[i].mlp.register_forward_hook(mlp))
        try:
            # Reuse upstream handle installation and cleanup with causal replacements.
            with patch.object(probe,'replace',factory):
                hidden = probe.intervene(self.net,self.args,None,None,layers,'zero')
            self.last = hidden[:,-1]
            return self.margin(hidden)
        finally:
            for h in handles:
                h.remove()
