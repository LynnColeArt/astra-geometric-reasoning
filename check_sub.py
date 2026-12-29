"""Audit address selection independently of model outputs, including sign flips."""

import random

from substitute import compile_routes, encode, ROOT, rows, PANELS
from puzzles import parse, RULES


def checks():
    for prefix in ("bind", "walk"):
        chosen = {tuple(h) for k in (prefix, "shared") for h in PANELS[k]}
        random_heads = {tuple(h) for k in (prefix, "shared") for h in PANELS[k + "_control0"]}
        assert len(chosen) == len(random_heads) == 8 and chosen.isdisjoint(random_heads)
        assert sorted(layer for layer, h in chosen) == sorted(layer for layer, h in random_heads)
    for split, n in [("primary", 128), ("primary", 64), ("depth", 128), ("language", 64)]:
        data = list(rows(ROOT / (split + ".jsonl")))
        count = 0
        for group in random.Random(1701).sample(range(len(data) // 4), n):
            quartet = data[4 * group : 4 * group + 4]
            for j, r in enumerate(quartet):
                prompt = r["prompt"]
                ids, starts, walk = compile_routes(prompt)
                own, alt = r["proof"][:-1], quartet[j ^ 1]["proof"][:-1]

                def read(span):
                    assert max(span) < -1 and min(span) >= -len(ids)
                    return [ids[k] for k in span]

                prior = None
                for level, (a, b) in enumerate(zip(own, alt, strict=True)):
                    current = [encode(" " + a), encode(" " + b)]
                    if level:
                        assert walk[tuple(prior[0])] == walk[tuple(prior[1])][::-1]
                        pair = walk[tuple(prior[0])]
                    else:
                        pair = starts
                    assert list(map(read, pair)) == current
                    prior = current
                assert all(tuple(t) not in walk for t in prior)
                assert len(walk) == 2 * (len(own) - 1)

                # Changing either terminal polarity can move offsets but must leave the
                # deterministic pair of category reads unchanged.
                edges, _, _, _ = parse(prompt, r["style"])
                for a, b, k in edges:
                    if k:
                        forms = RULES[r["style"]]
                        changed = prompt.replace(
                            forms[k].format(a, b) + ".", forms[-k].format(a, b) + "."
                        )
                        assert changed != prompt
                        other_ids, other_start, other_walk = compile_routes(changed)

                        def content(tokens, spans):
                            return [[tokens[i] for i in s] for s in spans]

                        assert content(ids, starts) == content(other_ids, other_start)
                        assert walk.keys() == other_walk.keys()
                        assert all(
                            content(ids, walk[key]) == content(other_ids, other_walk[key])
                            for key in walk
                        )
                        count += 1
        print(split, n, "quartets passed, terminal edits", count, flush=True)


if __name__ == "__main__":
    checks()
