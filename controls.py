"""Fit two Bernoulli-label multinomial naive Bayes controls on separate quartets."""
from collections import Counter
from math import log
from time import perf_counter
import json
import re
from common import rows, digest
from puzzles import parse, generate, SIZES, oracle


def features(text):
    return re.findall(r'\w+',text.lower())


def fit(data, query):
    counts = [Counter(),Counter()]
    for r in data:
        text = r['prompt']
        counts[r['gold']=='True'].update(features(text.split('. ')[-1] if query else text))
    vocab = counts[0].keys() | counts[1].keys()
    def odds(c,w):
        return log((1+c[w])/(c.total()+len(vocab)))
    return {w:odds(counts[1],w)-odds(counts[0],w) for w in vocab}


def predict(r):
    text = r['prompt']
    edges,facts,who,target = parse(text,r['style'])
    signs = [k for a,b,k in edges if b==target]
    return dict(oracle=oracle(edges,facts[who],target)[0]>0,
                first=signs[0]>0,last=signs[-1]>0,majority=sum(signs)>0,
                query=sum(query.get(w,0) for w in features(text.split('. ')[-1]))>0,
                bag=sum(bag.get(w,0) for w in features(text))>0)


if __name__=='__main__':
    SIZES['train'] = 8000
    train = list(generate('train'))
    bag,query = fit(train,False),fit(train,True)
    with open('controls.jsonl','x') as f:
        for r in rows('all.jsonl'):
            t = perf_counter()
            preds = predict(r)
            seconds = perf_counter()-t
            assert str(preds['oracle'])==r['gold']
            record = {k:v for k,v in r.items() if k not in ('prompt','proof')}
            print(json.dumps(dict(**record,prompt_hash=digest(r['prompt']),seconds=seconds,
                                  **{k:str(v) for k,v in preds.items()})),file=f)
