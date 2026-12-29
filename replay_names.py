"""Secondary audit on the exact name-switch cases from the previous study."""
from pathlib import Path
import json
import sys
from common import digest,guard,rows
from score import index,checked

SEEDS = (1701,6019,23887)


def run():
    import torch
    from reasoner import GPT
    from decoding import generate
    from corpus import enc
    from safetensors.torch import load_file
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.14)
    model = GPT().cuda().eval()
    for seed in SEEDS:
        for arm in ('BTR','TR'):
            folder = Path(f'{arm}-{seed}')
            model.load_state_dict(load_file(folder/'final.safetensors'))
            for mode in ('primary','swapped'):
                data = list(rows(f'prior-{mode}.jsonl'))
                with (folder/f'prior-{mode}.jsonl').open('x') as f:
                    for i in range(0,len(data),64):
                        guard()
                        group = data[i:i+64]
                        out = generate(model,[r['prompt'] for r in group],0,32,mixed=False)
                        for r,(ids,gap) in zip(group,out,strict=True):
                            row = dict(group=r['group'],variant=r['variant'],gold=r['gold'],
                                       pred='invalid' if gap is None else str(gap>0),margin=gap,
                                       generated=enc.decode(ids),prompt_hash=digest(r['prompt']))
                            print(json.dumps(row),file=f)
                print(folder,mode,flush=True)


def score():
    ref = [index(rows(f'prior-{mode}.jsonl')) for mode in ('primary','swapped')]
    a,b = ref
    assert a.keys()==b.keys() and len(a)==4000
    for key in a:
        body,q = a[key]['prompt'].rsplit('True or false: ',1)
        other,p = b[key]['prompt'].rsplit('True or false: ',1)
        assert body==other and q!=p and q.split()[1:]==p.split()[1:]
    results = []
    for seed in SEEDS:
        for arm in ('BTR','TR'):
            folder = Path(f'{arm}-{seed}')
            x,y = [checked(folder/f'prior-{m}.jsonl',r) for m,r in zip(('primary','swapped'),ref)]
            for same in (False,True):
                keys = [k for k in a if (a[k]['gold']==b[k]['gold'])==same]
                n = len(keys)
                assert n==2000
                valid = [k for k in keys if 'invalid' not in (x[k]['pred'],y[k]['pred'])]
                results.append(dict(arm=arm,seed=seed,same=same,n=n,invalid=n-len(valid),
                    both=sum(x[k]['pred']==a[k]['gold'] and y[k]['pred']==b[k]['gold'] for k in keys)/n,
                    changed=sum(x[k]['pred']!=y[k]['pred'] for k in valid)/n,
                    identical=sum(x[k]['generated']==y[k]['generated'] for k in valid)/n))
    Path('name_replay.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    if '--score-only' not in sys.argv:
        run()
    score()
