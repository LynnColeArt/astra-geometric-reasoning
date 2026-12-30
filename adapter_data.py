"""Locked terminal-grammar splits with matched subject and polarity counterfactuals."""

from pathlib import Path
import random
import json
import hashlib
from binding_data import quartet
from puzzles import parse, oracle

TRAIN = {
    "canonical": ("All {c} are {p}", "No {c} is {p}"),
    "each": ("Each {c} is {p}", "Each {c} is not {p}"),
    "always": ("A {c} is always {p}", "A {c} is never {p}"),
    "members": ("Members of {c} are {p}", "Members of {c} are not {p}"),
}
HELD = {
    "conditional": (
        "If something is a {c}, then it is {p}",
        "If something is a {c}, then it is not {p}",
    ),
    "relative": ("Anything that belongs to {c} is {p}", "Anything that belongs to {c} is not {p}"),
    "property_first": ("Being {p} is required for a {c}", "Being {p} is forbidden for a {c}"),
    "exception": ("Without exception, every {c} is {p}", "Without exception, no {c} is {p}"),
}
FORMS = {**TRAIN, **HELD}
assert len(set(sum(FORMS.values(), ()))) == 16


def generate(split, n):
    rng = random.Random("four-head-v1-" + split)
    for i in range(n):
        d = 2 + i % 3
        template = (d, rng.randrange(d), rng.randrange(d), rng.randrange(2), rng.randint(1, 4))
        q = list(quartet("adapter" + split, i, template, rng))
        pair = q[2 * (i % 2) : 2 * (i % 2) + 2]
        grammars = (
            list(HELD) + ["canonical", "each"]
            if split == "test"
            else [list(TRAIN)[(i // 3 + i % 3) % 4]]
        )
        for grammar in grammars:
            for flip in (0, 1):
                for row in pair:
                    edges, facts, who, prop = parse(row["prompt"], 0)
                    prompt = row["prompt"]
                    changed = []
                    for c, p, k in edges:
                        sign = -k if flip else k
                        if k:
                            old = TRAIN["canonical"][int(k < 0)].format(c=c, p=p) + "."
                            new = FORMS[grammar][int(sign < 0)].format(c=c, p=p) + "."
                            assert prompt.count(old) == 1
                            prompt = prompt.replace(old, new)
                        changed.append((c, p, sign))
                    ans, path = oracle(changed, facts[who], prop)
                    assert path == row["proof"] and (ans == 1) == (
                        (row["gold"] == "True") != bool(flip)
                    )
                    yield dict(
                        split=split,
                        graph=i,
                        grammar=grammar,
                        subject=row["variant"] % 2,
                        flip=flip,
                        prompt=prompt,
                        proof=path[:-1],
                        gold=int(ans > 0),
                    )


if __name__ == "__main__":
    seen = set()
    for split, n in [("train", 256), ("dev", 48), ("test", 64)]:
        data = list(generate(split, n))
        texts = {r["prompt"] for r in data}
        assert len(texts) == len(data) and not seen.intersection(texts)
        seen.update(texts)
        b = "".join(json.dumps(row) + "\n" for row in data).encode()
        Path("adapt-" + split + ".jsonl").write_bytes(b)
        print(split, len(data), hashlib.sha256(b).hexdigest())
