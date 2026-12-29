"""Post hoc primary-only sensitivity. No weight updates or model selection."""
import json
import time
from pathlib import Path
import torch
from safetensors.torch import load_file
from evaluate import records,inputs
from common import digest,guard
from batches import pack
from corpus import answers
from reasoner import GPT
from score import metrics,interval
import numpy as np


@torch.no_grad()
def main():
    data = records('primary')
    x = inputs(data)
    torch.cuda.set_per_process_memory_fraction(.14)
    torch.set_float32_matmul_precision('highest')
    model = GPT().cuda().eval()
    grouped = {}
    stats = []
    for seed in (1701,6019,23887):
        for arm in 'ADEF':
            path = Path(f'{arm}-{seed}')
            model.load_state_dict(load_file(path/'final.safetensors'))
            k = 0 if arm=='A' else 4
            out = []
            start = time.monotonic()
            for i in range(0,len(data),32):
                guard()
                batch = pack(x[i:i+32],k)
                h = model(*batch[:4],k)[0]
                logits = torch.nn.functional.linear(h,model.wte.weight[answers])
                gaps = (logits[:,1]-logits[:,0]).tolist()
                for r,gap in zip(data[i:i+32],gaps,strict=True):
                    out.append(dict(group=r['group'],variant=r['variant'],template=r['template'],
                                    pred=str(gap>0),margin=gap,gold=r['gold'],prompt_hash=digest(r['prompt'])))
            (path/'fp32.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in out))
            scores,t,summary = metrics(out,'pred')
            grouped.setdefault(arm,[]).append(scores)
            summary.update(seed=seed,arm=arm,ties=sum(r['margin']==0 for r in out))
            print(path,time.monotonic()-start,summary,flush=True)
            stats.append(summary)
    effects = []
    for arm in 'DFA':
        delta = np.array(grouped['E'])-np.array(grouped[arm])
        effects.append(dict(contrast='E-'+arm,delta=delta.mean(),by_seed=delta.mean(1).tolist(),
                            ci=interval(delta.mean(0),t)))
    Path('sensitivity.json').write_text(json.dumps(dict(stats=stats,effects=effects),indent=2)+'\n')


if __name__=='__main__':
    main()
