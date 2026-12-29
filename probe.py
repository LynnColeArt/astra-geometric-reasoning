"""Within each label, distinguish the next category from the opposite branch's."""
from collections import Counter
import re
import numpy as np


def diagnose(train,x,test,z):
    data = train+test
    vocab = sorted({r['proof'][1] for r in data})
    ids = {word:i for i,word in enumerate(vocab)}
    target = np.array([ids[r['proof'][1]] for r in data])
    assert all(r['group']==data[i^1]['group'] and target[i]!=target[i^1]
               for i,r in enumerate(data))
    bag = np.zeros((len(data),len(ids)))
    for i,r in enumerate(data):
        for w,count in Counter(re.findall(r'\w+',r['prompt'])).items():
            if w in ids:
                bag[i,ids[w]]=count
    hidden = np.concatenate((x,z)).astype(float)
    scores = {}
    for sign in ('False','True'):
        idx = np.array([i for i,r in enumerate(data) if r['gold']==sign])
        a,b = idx[idx<len(train)],idx[idx>=len(train)]
        centered = hidden[b]-hidden[b].mean(0)
        eig = np.linalg.eigvalsh(centered.T@centered).clip(min=0)
        probs = eig/eig.sum()
        rank = np.exp(-(probs*np.log(probs.clip(1e-30))).sum())
        rng = np.random.default_rng(1701)
        def ridge(features,shuffle=False):
            # Alphabet of possible predictions is fixed. Fit and scale on train only.
            design = features-features[a].mean(0)
            design = design / np.sqrt((design[a]**2).sum(1).mean())
            y = np.eye(len(vocab))[target[rng.permutation(a) if shuffle else a]]
            gram = design[a].T@design[a]
            coef = np.linalg.solve(gram+np.eye(gram.shape[0]),design[a].T@y)
            pred = design[b]@coef
            delta = pred[np.arange(len(b)),target[b]]-pred[np.arange(len(b)),target[b^1]]
            return float((delta>0).mean()+.5*(delta==0).mean())
        scores[sign] = dict(effective_rank=float(rank),hidden=ridge(hidden),
                            shuffled=ridge(hidden,True),lexical=ridge(bag))
    return scores
