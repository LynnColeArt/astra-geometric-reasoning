import torch
from batches import pack,DELIMITER
from corpus import answers
from common import rows
from reasoner import GPT
from deductions import example
from decoding import project,generate
from curriculum import objective

torch.manual_seed(1701)
torch.set_float32_matmul_precision('highest')
assert not torch.backends.cuda.matmul.allow_tf32
m = GPT().cuda()
gate = list(rows('gate.jsonl'))[:24]
data = [example(r) for r in gate]
for k in range(4):
    subset = [(p,s[k:],y) for p,s,y in data]
    batch = pack(subset,0,True)
    for i,(_,steps,_) in enumerate(subset):
        assert batch[2][i,:batch[3][i]+1].tolist()==sum(steps,[])+DELIMITER
    with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
        h,t,_,_ = m(*batch[:4],k,include_stop=True)
        assert t.shape[:2]==batch[2].shape
        for state in (h,t[:,0]):
            actual = project(state,m)
            with torch.autocast('cuda',enabled=False):
                ref = torch.nn.functional.linear(state.float(),m.wte.weight)
            assert actual.dtype==torch.float32 and torch.equal(actual,ref)
        changed = batch[2].clone()
        changed[:,0] = 0
        alt = m(batch[0],batch[1],changed,batch[3],k,include_stop=True)[1]
        assert torch.equal(t[:,0],alt[:,0])
        free = list(generate(m,[r['prompt'] for r in gate],k,1))
        first = [s[0] if s else DELIMITER[0] for s,_ in free]
        expected = project(t[:,0],m)
        regret = expected.max(1).values - expected[torch.arange(len(first)),first]
        print("BF16 top changes",int((regret>0).sum()),"max gap",regret.max().item())
    with torch.no_grad():
        t = m(*batch[:4],k,include_stop=True)[1]
        full = list(generate(m,[r["prompt"] for r in gate],k,1,mixed=False))
        assert [s[0] if s else DELIMITER[0] for s,_ in full]==project(t[:,0],m).argmax(-1).tolist()
    m.zero_grad()
    stats = objective(m,[x[:8] for x in batch],k,'gated',torch.tensor(answers,device='cuda'))
    grad = m.h[0].attn.c_attn.weight.grad.norm().item()
    assert torch.isfinite(stats).all() and grad>0
    print('slots',k,'projection',actual.dtype,'early gradient',grad)
print('PASS')
