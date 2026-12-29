"""Looking Glass source intervention: exchange two equal-length value spans."""
from pathlib import Path
import json
import numpy as np
import torch
from lg_adapter import HEADS, NAMES, Trace, Surface, inputs, model_for, guard, examples
from corpus import encode


def locate(ids,word,kind):
    # Facts end in "is a <root>." and category rules in "are <successor>.".
    intro = encode(' is a' if kind=='B' else ' are')
    span = encode(' '+word)
    pattern = intro+span+encode('.')
    start, = [i+len(intro) for i in range(len(ids)) if ids[i:i+len(pattern)]==pattern]
    return list(range(start,start+len(span)))


def indices(cases,task,kind,width):
    # Locate both spans in each recipient. History lengths can differ across sides.
    swaps = np.tile(np.arange(width),(len(cases),1))
    own = np.zeros_like(swaps,dtype=bool)
    other = np.zeros_like(own)
    for j,r in enumerate(cases):
        ids = r[task][0]
        def positions(case):
            idx = locate(ids,case['proof'][int(kind=='T')],kind)
            return [width-len(ids)+i for i in idx]
        ii, jj = positions(r), positions(cases[j^1])
        assert max(ii+jj) < width-1
        assert len(ii)==len(jj) and not set(ii)&set(jj)
        swaps[j,ii],swaps[j,jj] = jj,ii
        own[j,ii] = True
        other[j,jj] = True
    return [torch.as_tensor(x,device='cuda') for x in (swaps,own,other)]


def chunk(model,cases,task,panels):
    ids,pos,mask,goals = inputs(cases,task)
    x = model.wte(ids)+model.wpe(pos)
    a,b = goals[::2],goals[1::2]
    w = model.wte.weight[goals]-model.wte.weight[torch.stack((b,a),1).flatten()]
    net = Surface(model)
    with Trace(net,mask) as trace:
        baseline = (net((x,mask,None))[:,-1]*w).sum(1)
    assert torch.stack(trace.errors).max().item()<.001
    _,cache = model.run(x[:,:-1],mask[:,:,:-1,:-1],None)
    def score(past):
        return (model.run(x[:,-1:],mask[:,:,-1:],past)[0][:,-1]*w).sum(1)
    native = score(cache)
    assert (native-baseline).abs().max().item()<.005
    result = {'base':native}
    mass = torch.stack([trace.rows[i] for i in range(12)],1)
    for kind in ('B','T'):
        perm,own,other = indices(cases,task,kind,x.size(1))
        result[kind+'_mass'] = (mass*own[:,None,None,:]).sum(-1)
        result[kind+'_other'] = (mass*other[:,None,None,:]).sum(-1)
        for tag,heads in panels.items():
            past = list(cache)
            for layer in sorted({i for i,h in heads}):
                idx = [h for i,h in heads if i==layer]
                k,v = cache[layer]
                swap = perm[:,:-1][:,None,:,None].expand(-1,len(idx),-1,64)
                moved = v.clone()
                moved[:,idx] = v[:,idx].gather(2,swap)
                past[layer] = k,moved
            result[kind+'_'+tag] = score(past)
    return {tag:val.cpu().numpy() for tag,val in result.items()}


@torch.inference_mode()
def run():
    panels = {k:v for k,v in json.loads(Path('panels.json').read_text()).items()
              if '_' not in k or k.endswith('control0')}
    for family in ("bind","walk"):
        selected = panels[family]+panels["shared"]
        panels[family+"_joint"] = selected
        panels[family+"_rest"] = [h for h in HEADS if list(h) not in selected]
    union = panels["bind"]+panels["walk"]+panels["shared"]
    panels["union"] = union
    panels["rest"] = [h for h in HEADS if list(h) not in union]
    panels.update(all=HEADS)
    for name in NAMES[::2]:
        model = model_for(name)
        cases = examples('matched','BTR')
        for task in ('B','T'):
            blocks = []
            for i in range(0,len(cases),32):
                guard()
                blocks.append(chunk(model,cases[i:i+32],task,panels))
            arrays = {k:np.concatenate([d[k] for d in blocks]) for k in blocks[0]}
            np.savez_compressed(name+'-'+task+'-routes.npz',**arrays)
            print(name,task,[(k,float((a<0).mean())) for k,a in arrays.items() if a.ndim==1],flush=True)
        del model


if __name__=='__main__':
    run()
