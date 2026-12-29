import torch
from reasoner import GPT,partners,geometry
from batches import examples,pack

torch.manual_seed(1701)
model = GPT().cuda()
data = examples('dev.jsonl')
batch = pack(data[:8],4,width=128)
for y in (batch[-1], torch.tensor([0,1,0,1,1,0,1,0],device='cuda')):
    for shuffle in (False,True):
        a,b = partners(y,shuffle)
        idx = torch.arange(8,device='cuda')
        assert torch.equal(y[a],y) and torch.equal(y[b],1-y)
        for dest in (a,b):
            assert torch.equal(dest.sort().values,idx)
            assert ((dest//4!=idx//4)==shuffle).all()
for mixed in (False, True):
    outputs = []
    for cached in (False,True):
        with torch.autocast('cuda',torch.bfloat16,enabled=mixed):
            h,_,z,slots = model(*batch[:4],4,cached)
            loss = h[:,::23].square().mean()
        grads = torch.autograd.grad(loss,slots+[model.h[0].attn.c_attn.weight])
        print(mixed,cached,'gradients',[g.norm().item() for g in grads])
        assert all(torch.isfinite(g).all() and g.norm()>0 for g in grads)
        outputs.append((h.detach(),grads[-1]))
    for x,y in zip(*outputs):
        rel = ((x-y).norm()/x.norm()).item()
        print('relative error',rel)
        assert rel < (0.08 if mixed else 0.0002)
with torch.no_grad():
    for k in range(5):
        x = pack(data[:8],k,True)
        a,b,_,_ = model(*x[:4],k)
        assert b.shape[1]==x[2].size(1)-1
        no_proof = pack(data[:8],k)
        c = model(*no_proof[:4],k)[0]
        if not b.size(1):
            assert torch.equal(a,c)
        else:
            revised = list(x[:4])
            revised[2] = x[2].clone()
            revised[2][:,0] = 999
            torch.testing.assert_close(b[:,0],model(*revised,k)[1][:,0])
print('PASS')
