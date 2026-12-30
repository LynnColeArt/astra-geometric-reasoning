"""Separate first-category errors from later failures on identical prompts."""

from four_score import audit, key, HELD, SEEDS
from split_score import records, save


def paths():
    ref = audit()
    result = []
    for seed in SEEDS:
        cases = {}
        for row in records("BTR-" + seed + "-split.csv"):
            if (
                row["mode"] != "free"
                or row["grammar"] not in HELD
                or row["arm"] not in ("native", "traversal", "joint")
            ):
                continue
            k = key(row)
            first = row["text"].startswith(" " + ref[k]["proof"][0] + ".")
            exact = bool(int(row["trace"]))
            assert first or not exact
            cases.setdefault(k, {})[row["arm"]] = (first, exact)
        assert len(cases) == 1024
        for k, c in cases.items():
            graph, grammar, flip, subject = k
            result.append(
                dict(
                    seed=seed,
                    graph=graph,
                    grammar=grammar,
                    flip=flip,
                    subject=subject,
                    **{
                        arm + suffix: int(v)
                        for arm, z in c.items()
                        for suffix, v in zip(["_first", "_exact"], z)
                    },
                )
            )
    save("paths", result)
    for a in ["native", "traversal", "joint"]:
        first = sum(r[a + "_first"] for r in result)
        exact = sum(r[a + "_exact"] for r in result)
        print(a, "first", first, "exact", exact, "completion", exact / first)
    shared = [r for r in result if r["native_first"] and r["traversal_first"]]
    print(
        "both first correct",
        len(shared),
        "native exact",
        sum(r["native_exact"] for r in shared),
        "traversal exact",
        sum(r["traversal_exact"] for r in shared),
    )


if __name__ == "__main__":
    paths()
