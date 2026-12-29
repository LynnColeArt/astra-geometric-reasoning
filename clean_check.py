"""Exploratory paired dev control. Replace only the unreachable target property."""
import json
from pathlib import Path
from common import guard,digest
from corpus import clean,answers
from evaluate import records,inputs
from batches import pack
from reasoner import GPT
import torch
from safetensors.torch import load_file


@torch.no_grad()
def main():
    data = records('dev')
    for r in data:
        clean(r)
    encoded = inputs(data)
    Path('clean-dev.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in data))
    torch.cuda.set_per_process_memory_fraction(.14)
    model = GPT().cuda().eval()
    for seed in (1701,6019,23887):
        for arm in 'ADEF':
            path = Path(f'{arm}-{seed}')
            model.load_state_dict(load_file(path/'final.safetensors'))
            k = 0 if arm=='A' else 4
            with (path/'clean.jsonl').open('x') as f:
                for i in range(0,len(data),64):
                    guard()
                    batch = pack(encoded[i:i+64],k)
                    with torch.autocast('cuda',torch.bfloat16):
                        h = model(*batch[:4],k)[0]
                        logits = torch.nn.functional.linear(h,model.wte.weight).float()[:,answers]
                    gaps = (logits[:,1]-logits[:,0]).tolist()
                    for r,gap in zip(data[i:i+64],gaps,strict=True):
                        out = dict(group=r['group'],variant=r['variant'],template=r['template'],
                                   pred=str(gap>0),margin=gap,gold=r['gold'],prompt_hash=digest(r['prompt']))
                        print(json.dumps(out),file=f)
            print(path,flush=True)


if __name__=='__main__':
    main()
