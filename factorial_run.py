"""Regenerate one path per input, then cross the two policies at each cut."""

import csv
import json
import re
import torch
from adapter_data import FORMS
from corpus import enc
from stop_roll import rollout
from stop_policy import annotate
from dual_eval import (
    SEEDS,
    model_for,
    load,
    global_copy,
    read,
    score,
    guard,
    rows,
    key,
    DOT,
    proof,
    fingerprint,
)


def signed(prompt, path):
    prop = prompt.split()[-1][:-1]
    rules = {}
    for line in prompt.split(". ")[:-1]:
        for forms in FORMS.values():
            for j, form in enumerate(forms):
                m = re.fullmatch(form.format(c=r"(\w+)", p=prop), line)
                if m:
                    rules[m[1]] = 1 - j
    assert sorted(rules.values()) == [0, 1]
    if not path:
        return None
    assert path[-1] == DOT
    return rules.get(enc.decode(path[:-1]).split(".")[-1].strip())


@torch.no_grad()
def run(seed):
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    original = model.h[8]
    model.h[8] = global_copy(model, load(name, "traversal"))
    a, g = read(name, "isolated")
    data = list(rows("adapt-test.jsonl"))
    with open(name + "-stop.csv") as f:
        prior = {key(r): r for r in csv.DictReader(f)}
    assert len(data) == len(prior)
    with open(name + "-factorial.csv", "w") as f:
        w = csv.writer(f)
        w.writerow("graph grammar flip subject gold stop cut exact gap sign".split())
        for i in range(0, len(data), 128):
            guard()
            batch = data[i : i + 128]
            raw = rollout(model, a, g["direct"], [r["prompt"] for r in batch])
            values = iter(raw["learned"].tolist())
            paths = {"learned": [], "oracle": []}
            for r, ids in zip(batch, raw["ids"].tolist(), strict=True):
                old = prior[key(r)]
                assert ids == json.loads(old["ids"])
                states = annotate(r["prompt"], ids)
                dots = [j + 1 for j, v in enumerate(ids) if v == DOT]
                logits = [next(values) for _ in dots]
                assert logits == json.loads(old["old"])
                for k, flags in (
                    ("learned", [z > 0 for z in logits]),
                    ("oracle", [s == "end" for s in states]),
                ):
                    cut = next((d for d, y in zip(dots, flags, strict=True) if y), 0)
                    assert cut == int(old[k + "_stop"] or 0)
                    paths[k].append(ids[:cut])
            for k, p in paths.items():
                gaps = score(
                    model, original, a, batch, p, [j for j, v in enumerate(p) if v], ["both"]
                )["both"]
                for r, path, z in zip(batch, p, gaps, strict=True):
                    if path:
                        assert (z > 0) == (float(prior[key(r)][k + "_gap"]) > 0)
                    exact = path == proof(r)
                    if k == "oracle":
                        assert exact == bool(path)
                    sign = signed(r["prompt"], path)
                    if exact:
                        assert sign == r["gold"]
                    w.writerow([*key(r), r["gold"], k, len(path), int(exact), z, sign])
            print(name, i + len(batch))
    model.h[8] = original
    assert before == fingerprint(model)
    print(name, "frozen", before)


if __name__ == "__main__":
    for seed in SEEDS:
        run(seed)
