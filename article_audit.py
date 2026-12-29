"""Post hoc language-only grammar sensitivity. Preserve the locked strict scores."""
from binding_score import TESTS,SEEDS,trace,save
from common import rows
from score import index
import numpy as np

def main():
    data = index(rows('language.jsonl'))
    out = []
    for arm in ('BTR','TR'):
        for seed in SEEDS:
            results = index(r for r in rows(f'{arm}-{seed}/predictions.jsonl') if r['split']=='language')
            assert results.keys()==data.keys()
            for normalize in (False, True):
                matches = []
                first = []
                good = []
                for k,r in results.items():
                    raw = r['generated']
                    text = raw.replace(' a ',' ') if normalize else raw
                    path = data[k]['proof'][int(arm=='TR'):-1]
                    first.append(text.startswith(trace(path[:1+int(arm=='BTR')])))
                    match = text==trace(path) and r['pred']!='invalid'
                    matches.append(match)
                    good.append(match and r['pred']==r['gold'])
                out.append(dict(arm=arm,seed=seed,normalize=normalize,first_transition=np.mean(first),
                                complete=np.mean(matches),complete_and_right=np.mean(good)))
    save('article_audit',out)


if __name__=='__main__':
    main()
