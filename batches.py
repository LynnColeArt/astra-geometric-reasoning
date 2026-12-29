import random
import torch
from common import rows
from corpus import tokens,encode

DELIMITER = encode(' Answer')
assert len(DELIMITER)==1


def examples(path):
    result = []
    for r in rows(path):
        prefix,steps = tokens(r)
        result.append((prefix,steps,int(r['gold']=='True')))
    return result


def order(data,seed):
    rng = random.Random(seed)
    pairs = []
    for depth in (2,3,4):
        ids = [i for i in range(0,len(data),4) if len(data[i][1])==depth]
        rng.shuffle(ids)
        assert len(ids)%2==0
        for i,j in zip(ids[::2],ids[1::2]):
            pairs.append([i+v for v in range(4)]+[j+v for v in range(4)])
    rng.shuffle(pairs)
    assert sorted(i for pair in pairs for i in pair)==list(range(len(data)))
    return pairs


def pack(data,k,proof=False,width=None):
    width = width or max(len(r[0]) for r in data)
    prefixes,pad,tails,ends,labels = [],[],[],[],[]
    for pre,steps,label in data:
        n = width-len(pre)
        assert n>=0
        pad.append(n)
        prefixes.append([0]*n+pre)
        text = sum(steps[(k*len(steps)+3)//4:],[]) if proof else []
        ends.append(len(text))
        tails.append(text+DELIMITER)
        labels.append(label)
    m = max(map(len,tails))
    return tuple(torch.tensor(x,device='cuda') for x in (
        prefixes,pad,[t+[0]*(m-len(t)) for t in tails],ends,labels))
