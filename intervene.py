"""One supplied category, then unaided greedy continuation. No future targets supplied."""
from pathlib import Path
import json
from common import digest,rows,guard
from corpus import encode,enc
from decoding import generate
from reasoner import GPT
from safetensors.torch import load_file
from score import index
import torch

SEEDS = (1701,6019,23887)


def category(word):
    return encode(' '+word+'.')


def intervene(model,data,slot,inverse):
    for i in range(0,len(data),64):
        guard()
        chunk = data[i:i+64]
        targets = [chunk[j^int(inverse)] for j in range(len(chunk))]
        forced = [category(r['proof'][slot]) for r in targets]
        result = generate(model,[r['prompt'] for r in chunk],0,32,mixed=False,prefill=forced)
        for r,t,p,(ids,gap) in zip(chunk,targets,forced,result,strict=True):
            assert t['group']==r['group'] and (r['gold']!=t['gold'])==inverse
            suffix = sum((category(v) for v in t['proof'][slot+1:-1]),[])
            yield dict(group=r['group'],variant=r['variant'],depth=r['depth'],
                       prompt_hash=digest(r['prompt']),slot=slot,inverse=inverse,forced=enc.decode(p),
                       continuation=enc.decode(ids),expected=enc.decode(suffix),
                       exact=gap is not None and ids==suffix,gold=r['gold'],target=t['gold'],
                       pred='invalid' if gap is None else str(gap>0),margin=gap)


@torch.no_grad()
def prior():
    old = Path('../astra-deduction')
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.14)
    model = GPT().cuda().eval()
    data = list(rows(old/'primary.jsonl'))
    for seed in SEEDS:
        source = old/f'gated-{seed}'
        model.load_state_dict(load_file(source/'final.safetensors'))
        baseline = index(r for r in rows(source/'responses.jsonl') if r['split']=='primary')
        with open(f'prior-{seed}.jsonl','x') as f:
            for slot in (0,1):
                for inverse in (False,True):
                    n=correct=exact=0
                    for r in intervene(model,data,slot,inverse):
                        orig = baseline[r['group'],r['variant']]
                        assert orig['prompt_hash']==r['prompt_hash'] and orig['gold']==r['gold']
                        r.update(baseline=orig['pred'],revision=orig['revision'])
                        print(json.dumps(r),file=f)
                        n+=1
                        correct+=r['pred']==r['target']
                        exact+=r['exact']
                    f.flush()
                    print(seed,slot,inverse,n,correct,exact,flush=True)


if __name__=='__main__':
    prior()
