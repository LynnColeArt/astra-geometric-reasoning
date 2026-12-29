"""Pair each original answer to the name-swapped question on the same facts."""
import json
from pathlib import Path
from common import rows,digest
from score import index
from summarize_deductions import ARMS,SEEDS


def main():
    a = index(rows('primary.jsonl'))
    b = index(rows('swapped.jsonl'))
    assert a.keys()==b.keys()
    for key in a:
        rules,q = a[key]['prompt'].rsplit('True or false: ',1)
        rules2,q2 = b[key]['prompt'].rsplit('True or false: ',1)
        assert rules==rules2 and q!=q2 and q.split()[1:]==q2.split()[1:]
    results = []
    for arm in ARMS:
        for seed in SEEDS:
            path = Path(f'{arm}-{seed}')
            before = index(r for r in rows(path/'responses.jsonl')
                           if r['split']=='primary' and r['mode']=='trained')
            after = index(rows(path/'swapped.jsonl'))
            assert a.keys()==before.keys()==after.keys()
            for key,r in after.items():
                assert r['gold']==b[key]['gold'] and r['prompt_hash']==digest(b[key]['prompt'])
            for same in (True,False):
                pairs = [(before[key],after[key]) for key in a
                         if (a[key]['gold']==b[key]['gold'])==same]
                n = len(pairs)
                assert n==2000
                valid = [(x,y) for x,y in pairs if 'invalid' not in (x['pred'],y['pred'])]
                results.append(dict(arm=arm,seed=seed,same=same,n=n,invalid=n-len(valid),
                    changed=sum(x['pred']!=y['pred'] for x,y in valid)/n,
                    both=sum(x['pred']==x['gold'] and y['pred']==y['gold'] for x,y in valid)/n,
                    both_wrong=sum(x['pred']!=x['gold'] and y['pred']!=y['gold'] for x,y in valid)/n,
                    identical_text=sum(x['generated']==y['generated'] for x,y in valid)/n))
    Path('subject_results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
