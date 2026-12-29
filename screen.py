"""Calibrate on dev only. Screen 144 attention heads and 12 MLP branches."""
import json
from pathlib import Path
import time
import torch
from lg_adapter import HEADS,MLPS,NAMES,examples,model_for,Trial,validate,guard,probe


@torch.inference_mode()
def screen(name):
    model = model_for(name)
    cases = examples('dev',name.split('-')[0])
    audit = validate(model,cases[:8])
    records = []
    start = time.monotonic()
    for task in ('B','T'):
        sets = []
        for i in range(0,len(cases),64):
            guard()
            trial = Trial(model,cases[i:i+64],task)
            audit.setdefault('cache_error',[]).append(trial.error)
            identity = trial.run(HEADS+MLPS,'identity')
            assert torch.equal(trial.base,identity)
            all_swap = trial.run(HEADS+MLPS)
            # The identical last input token means swapping every branch reproduces donor.
            torch.testing.assert_close(all_swap,-trial.base.view(-1,2).flip(1).flatten(),atol=1e-4,rtol=1e-5)
            sets.append(torch.stack([trial.base]+[trial.run([h]) for h in HEADS+MLPS]))
        margins = torch.cat(sets,1).cpu()
        base = margins[0]
        for (layer,head),out in zip(HEADS+MLPS,margins[1:],strict=True):
            records.append(dict(task=task,layer=layer,head=head,base=base.mean().item(),
                                drop=(base-out).mean().item(),flip=((base>0)&(out<0)).float().mean().item()))
        print(name,task,len(cases),time.monotonic()-start,flush=True)
    probe.table(Path(name+'.csv'),records)
    Path(name+'.json').write_text(json.dumps(audit))
    del model


if __name__=='__main__':
    for name in NAMES:
        screen(name)
