"""Post hoc subject-binding control on the same primary quartet members."""
from pathlib import Path
import json
import sys
import torch
from safetensors.torch import load_file
from common import rows,guard,digest
from deductions import check
from puzzles import parse,oracle
from decoding import generate
from corpus import enc
from reasoner import GPT


def swap(r):
    edges,facts,who,prop = parse(r['prompt'],r['style'])
    other, = set(facts)-{who}
    body,query = r['prompt'].rsplit('True or false: ',1)
    prompt = body+'True or false: '+query.replace(who+' is ',other+' is ')
    sign,proof = oracle(edges,facts[other],prop)
    rec = dict(r,prompt=prompt,gold=str(sign==1),proof=proof)
    check(rec)
    assert (r['gold']==rec['gold'])==(facts[who]==facts[other])
    return rec


@torch.no_grad()
def main():
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.14)
    model = GPT().cuda().eval()
    data = [swap(r) for r in rows('primary.jsonl')]
    Path('swapped.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in data))
    for seed in (1701,6019,23887):
        for arm in ('gated','fixed'):
            root = Path(f'{arm}-{seed}')
            k = list(rows(root/'gate.jsonl'))[-1]['k']
            model.load_state_dict(load_file(root/'final.safetensors'))
            with (root/'swapped.jsonl').open('x') as f:
                for i in range(0,len(data),64):
                    guard()
                    chunk = data[i:i+64]
                    out = generate(model,[r['prompt'] for r in chunk],k,32,mixed=False)
                    for r,(ids,gap) in zip(chunk,out,strict=True):
                        record = dict(group=r['group'],variant=r['variant'],gold=r['gold'],
                                      prompt_hash=digest(r['prompt']),generated=enc.decode(ids),
                                      pred=str(gap>0) if gap is not None else 'invalid',margin=gap)
                        print(json.dumps(record),file=f)
            print(root,flush=True)


if __name__=='__main__':
    main()
