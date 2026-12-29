"""Exploratory shared-head blocking, transmission, and joint knockout on matched cases."""
from pathlib import Path
import json
from contextlib import contextmanager
import torch
from lg_adapter import NAMES,Trial,examples,model_for,guard,probe


@contextmanager
def capture_shared(tr,shared,record,restore=False):
    handles = []
    def make(layer,head):
        def hook(module,args):
            x = args[0]
            y = x.view(*x.shape[:2],12,64)
            if restore:
                y = y.clone()
                y[:,:,head] = tr.source[layer][:,:,head]
                return (y.reshape_as(x),)
            record[layer,head] = y[:,:,head].clone()
        return hook
    try:
        for i,h in shared:
            handles.append(tr.net.model.h[i].attn.c_proj.register_forward_pre_hook(make(i,h)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def trials(tr,own,other,shared):
    record = {}
    yield 'base',tr.base
    with capture_shared(tr,shared,record):
        out = tr.run(own)
    yield 'swap',out
    with capture_shared(tr,shared,record,restore=True):
        out = tr.run(own)
    yield 'block_shared',out
    # Transplant only the downstream changes at shared heads into the native run.
    original = tr.donor
    tr.donor = dict(original)
    for i,h in shared:
        tr.donor[i] = tr.donor[i].clone()
        tr.donor[i][:,:,h] = record[i,h]
    yield 'via_shared_only',tr.run(shared)
    tr.donor = original
    for tag,group in [('own',own),('other',other),('shared',shared),
                      ('own_shared',own+shared),('other_shared',other+shared),
                      ('all',own+other+shared)]:
        yield 'zero_'+tag,tr.run(group,'zero')


@torch.inference_mode()
def main():
    panels = {g:list(map(tuple,p)) for g,p in json.loads(Path('panels.json').read_text()).items()}
    records = []
    for name in NAMES[::2]:
        model = model_for(name)
        cases = examples('matched','BTR')
        for task in ('B','T'):
            own,other = ('bind','walk') if task=='B' else ('walk','bind')
            for i in range(0,len(cases),64):
                guard()
                subset = cases[i:i+64]
                tr = Trial(model,subset,task)
                for tag,out in trials(tr,panels[own],panels[other],panels['shared']):
                    for r,b,x in zip(subset,tr.base.tolist(),out.tolist(),strict=True):
                        records.append(dict(name=name,task=task,group=r['group'],variant=r['variant'],
                                            tag=tag,base=b,margin=x))
            print(name,task,flush=True)
        del model
    probe.table(Path('mediation.csv'),records)


if __name__=='__main__':
    main()
