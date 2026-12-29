"""At later proof positions exchange the relevant and foil rule values."""
import json
from pathlib import Path
import torch
from lg_adapter import ROOT, HEADS, NAMES, inputs, model_for, guard, rows, encode, probe
from routing import indices


def deeper(hop):
    data = list(rows(ROOT/'depth.jsonl'))
    for i in range(0,len(data),4):
        pair = data[i:i+2]
        step = [(r['proof'][hop],r['proof'][hop+1]) for r in pair]
        target = [encode(' '+b+'.') for a,b in step]
        if len(target[0])!=len(target[1]) or target[0][0]==target[1][0]:
            continue
        for r,(a,b),goal in zip(pair,step,target):
            prefix = encode(r['prompt']+'\n')+sum([encode(' '+w+'.') for w in r['proof'][:hop+1]],[])
            yield dict(group=r['group'],depth=r['depth'],proof=[a,b],T=(prefix,goal))


@torch.inference_mode()
def main():
    p = json.loads(Path('panels.json').read_text())
    groups = {k:p[k] for k in ('bind','walk','shared','walk_control0')}
    groups.update(joint=p['walk']+p['shared'],all=HEADS)
    results = []
    for name in NAMES[::2]:
        model = model_for(name)
        for hop in (1,2,3):
            cases = list(deeper(hop))
            for i in range(0,len(cases),32):
                guard()
                batch = cases[i:i+32]
                ids,pos,mask,goals = inputs(batch,'T',suffix=None)
                # Each side has its own verified history and native query.
                x = model.wte(ids)+model.wpe(pos)
                _,kv = model.run(x[:,:-1],mask[:,:,:-1,:-1],None)
                contrast = model.wte.weight[goals]-model.wte.weight[goals.view(-1,2).flip(1).flatten()]
                perm,_,_ = indices(batch,'T','T',x.size(1))
                for label,selected in [('native',[])]+list(groups.items()):
                    past = list(kv)
                    for layer in {a for a,h in selected}:
                        heads = [h for a,h in selected if a==layer]
                        k,v = kv[layer]
                        moved = v.clone()
                        moved[:,heads] = v[:,heads].gather(2,perm[:,None,:-1,None].expand(-1,len(heads),-1,64))
                        past[layer] = k,moved
                    h = model.run(x[:,-1:],mask[:,:,-1:],past)[0]
                    scores = ((h[:,-1]*contrast).sum(-1)).tolist()
                    if label=='native':
                        native=scores
                    for j,r in enumerate(batch):
                        results.append(dict(name=name,hop=hop+1,group=r['group'],side=j%2,
                                            mode=label,base=native[j],margin=scores[j]))
            print(name,hop+1,len(cases),flush=True)
        del model
    probe.table(Path('later.csv'),results)


if __name__=='__main__':
    main()
