import torch
from binding_train import ARMS,prepare,objective,masks
from binding_data import example
from batches import DELIMITER
from common import rows
from corpus import answers
from decoding import project
from reasoner import GPT

torch.manual_seed(1701)
torch.set_float32_matmul_precision('highest')
assert not torch.backends.cuda.matmul.allow_tf32
m = GPT().cuda()
data = [example(r) for r in rows('dev.jsonl')][:24]
for arm in ARMS:
    batch = prepare(data,arm)
    p,pad,tail,end,y,start = batch
    b,t,s = masks(tail.size(1),start,end)
    for j,(_,steps,_) in enumerate(data):
        assert tail[j,b[j]].tolist()==(steps[0] if arm=='BTR' else [])
        assert tail[j,t[j]].tolist()==sum(steps[1:],[])
        assert tail[j,s[j]].tolist()==DELIMITER
    with torch.no_grad(),torch.autocast('cuda',torch.bfloat16):
        h,states,_,_ = m(p,pad,tail,end,0,include_stop=True)
        for state in (h,states[:,0]):
            got = project(state,m)
            with torch.autocast('cuda',enabled=False):
                ref = torch.nn.functional.linear(state.float(),m.wte.weight)
            assert torch.equal(got,ref) and got.dtype==torch.float32
        altered = tail.clone()
        altered[:,0] = 10
        alt = m(p,pad,altered,end,0,include_stop=True)[1]
        assert torch.equal(alt[:,0],states[:,0])
    m.zero_grad()
    values = objective(m,batch,0,arm,torch.tensor(answers,device='cuda'))
    assert torch.isfinite(values).all() and m.h[0].attn.c_attn.weight.grad.norm()>0
    assert (values[1]>0).item()==(arm=='BTR')
    print(arm,'fp32',values.tolist())
print('PASS')
