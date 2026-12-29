"""GPT-2 with differentiable per-layer KV tuples and a full-prefix reference."""
import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file

WIDTH = 768


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = nn.LayerNorm(WIDTH)
        self.ln_2 = nn.LayerNorm(WIDTH)
        self.attn = nn.ModuleDict(dict(c_attn=nn.Linear(WIDTH,3*WIDTH),
                                       c_proj=nn.Linear(WIDTH,WIDTH)))
        self.mlp = nn.ModuleDict(dict(c_fc=nn.Linear(WIDTH,4*WIDTH),
                                      c_proj=nn.Linear(4*WIDTH,WIDTH)))

    def forward(self,x,mask,past):
        b,t,_ = x.shape
        q,k,v = self.attn.c_attn(self.ln_1(x)).view(b,t,3,12,64).permute(2,0,3,1,4).unbind()
        if past is not None:
            k = torch.cat((past[0],k),2)
            v = torch.cat((past[1],v),2)
        y = F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        x = x+self.attn.c_proj(y.transpose(1,2).reshape(b,t,WIDTH))
        return x+self.mlp.c_proj(F.gelu(self.mlp.c_fc(self.ln_2(x)),approximate='tanh')), (k,v)


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Embedding(50257,WIDTH)
        self.wpe = nn.Embedding(1024,WIDTH)
        self.h = nn.ModuleList(Block() for _ in range(12))
        self.ln_f = nn.LayerNorm(WIDTH)
        state = load_file('gpt2.safetensors')
        for key in list(state):
            if key.endswith('attn.bias') and not key.endswith('c_attn.bias'):
                del state[key]
            elif key.endswith(('c_attn.weight','c_fc.weight','c_proj.weight')):
                state[key] = state[key].T
        self.load_state_dict(state)
        self.aux = nn.Sequential(nn.Linear(WIDTH,256),nn.GELU(),nn.Linear(256,2))

    def run(self,x,mask,past):
        cache = []
        for j,block in enumerate(self.h):
            x,kv = block(x,mask,None if past is None else past[j])
            cache.append(kv)
        return self.ln_f(x),cache

    def forward(self,prompt,padding,tail,end,k,cached=True,include_stop=False):
        # Left pad only the prompt. Right padding after the delimiter has no targets.
        b,p = prompt.shape
        total = p+k+tail.size(1)
        t = torch.arange(total,device=prompt.device)
        pos = (t[None,:]-padding[:,None]).clamp_min(0)
        mask = ((t[None,:] >= padding[:,None])[:,None,None,:] &
                (t[:,None] >= t[None,:])[None,None,:,:])
        x = self.wte(prompt)+self.wpe(pos[:,:p])
        suffix = self.wte(tail)+self.wpe(pos[:,p+k:])
        cache = None
        slots = []
        for i in range(k):
            n = p+i
            hidden,cache = self.run(x,mask[:,:,n-x.size(1):n,:n],cache)
            slots.append(hidden[:,-1:])
            next_input = slots[-1]+self.wpe(pos[:,n:n+1])
            if cached:
                x = next_input
            else:
                x = torch.cat((x,next_input),1)
                cache = None
        x = torch.cat((x,suffix),1)
        h,_ = self.run(x,mask[:,:,-x.size(1):,:],cache)
        suffix_h = h[:,-tail.size(1):]
        answer = suffix_h[torch.arange(b,device=x.device),end]
        # Previous hidden state predicts each proof token and optionally the delimiter.
        proof = h[:,-tail.size(1)-1:(-1 if include_stop else -2)]
        z = h[:,-tail.size(1)-1] if k else None
        return answer,proof,z,slots


def partners(y,shuffle):
    i = torch.arange(8,device=y.device)
    # Variant bits: 1 toggles the query subject and 2 toggles the other.
    perm = i ^ 4 ^ (y[0]^y[4]) if shuffle else i
    return perm^2,perm^1


def geometry(z,y,shuffle):
    a,b = partners(y,shuffle)
    u = F.normalize(z.float(),eps=1e-8)
    inv = (1-(u*u[a]).sum(-1)).mean()
    hinge = F.relu((u*u[b]).sum(-1)-0.8).mean()
    return inv,hinge
