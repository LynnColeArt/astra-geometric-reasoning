import hashlib
import json
import time
from pathlib import Path


def rows(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


INITIAL_SWAP = int(Path("/proc/vmstat").read_text().split("pswpout ")[1].split()[0])

def guard():
    mem = dict(line.split(':') for line in Path('/proc/meminfo').read_text().splitlines())
    available = int(mem['MemAvailable'].split()[0])
    swap = int(mem['SwapTotal'].split()[0]) - int(mem['SwapFree'].split()[0])
    if available < 8 * 1024**2 or int(Path("/proc/vmstat").read_text().split("pswpout ")[1].split()[0]) - INITIAL_SWAP > 8192:
        raise MemoryError((available, swap))
    return available


def replay(root):
    gold = {}
    for r in rows(next(root.glob('demo/data/packets/vanilla*/pair-results.jsonl'))):
        if r['model_id'] == 'sophontic-geometric-reasoning-124m':
            for side in ['original', 'perturbed']:
                key = r['pair_id'], side
                assert key not in gold and r[side]['correct']
                gold[key] = r[side]['parsed_answer']
    assert len(gold) == 6000
    for r in rows('requests.jsonl'):
        g, v = r['pair_id'], r['side']
        yield dict(group=g, variant=v, gold=gold.pop((g, v)), prompt=r['prompt'],
                   split='archive', template=g.split('-flip')[0])
    assert not gold


def measure(data, predict, out, batch, model, mode, torch):
    predict(data[:2])
    times = []
    for row in data[:32]:
        t = time.perf_counter()
        predict([row])
        times.append(time.perf_counter() - t)
    print(model, mode, 'warm median/p95 s', sorted(times)[16], sorted(times)[30],
          'serial estimate', sum(times)*len(data)/32, flush=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with open(out, 'x') as f:
        for i in range(0, len(data), batch):
            chunk = data[i:i+batch]
            mem = guard()
            t = time.perf_counter()
            result = predict(chunk)
            elapsed = time.perf_counter() - t
            for row, ans in zip(chunk, result, strict=True):
                meta = {k:v for k,v in row.items() if k not in ('prompt','proof')}
                record = dict(**meta, **ans, model=model, mode=mode, run=out,
                              prompt_hash=digest(row['prompt']), batch_seconds=elapsed,
                              batch=len(chunk), available_kib=mem,
                              peak_bytes=torch.cuda.max_memory_allocated())
                record['valid'] = ans['pred'] in ('True','False')
                print(json.dumps(record), file=f)
            f.flush()
            if not i % (batch*20):
                print(i, time.perf_counter()-start, flush=True)
    print('wall', time.perf_counter()-start)
