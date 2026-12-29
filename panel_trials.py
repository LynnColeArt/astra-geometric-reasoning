"""Transfer a frozen panel across checkpoints without retuning."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from lg_adapter import NAMES,guard,Trial,examples,model_for


def designs(panels,deep):
    for tag,heads in panels.items():
        for mode in ('swap','zero'):
            yield tag,heads,mode,None
        if '_' not in tag:
            yield tag,heads,'swap',-1
            if deep:
                for j in range(len(heads)):
                    yield f'{tag}-omit{j}',heads[:j]+heads[j+1:],'swap',None
                    yield f'{tag}-only{j}',heads[j:j+1],'swap',None
    for family in ('bind','walk'):
        yield family+'+shared',panels[family]+panels['shared'],'swap',None


@torch.inference_mode()
def run(name):
    model = model_for(name)
    panels = {g:list(map(tuple,p)) for g,p in json.loads(Path('panels.json').read_text()).items()}
    start = time.monotonic()
    for task in ('B','T'):
        cases = examples('primary',name.split('-')[0])
        tests = list(designs(panels,name.startswith('BTR')))
        results = []
        for i in range(0,len(cases),64):
            guard()
            tr = Trial(model,cases[i:i+64],task)
            assert torch.equal(tr.base,tr.run(panels['bind'],'identity'))
            out = [tr.base]
            for tag,heads,mode,position in tests:
                out.append(tr.run(heads,mode,position))
            results.append(torch.stack(out).cpu())
        tags = ['base']+[f'{g}:{m}:{p}' for g,_,m,p in tests]
        arr = torch.cat(results,1).numpy()
        assert np.isfinite(arr).all()
        np.savez_compressed(f'{name}-{task}.npz',tags=tags,margins=arr,
                            **{k:[r[k] for r in cases] for k in ('group','template','variant','depth','order','correct_root')})
        print(name,task,len(cases),time.monotonic()-start,flush=True)


if __name__=='__main__':
    for name in NAMES:
        run(name)
