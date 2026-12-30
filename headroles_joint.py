"""Exploratory cross-block joint exchanges at selected read positions."""

import torch
from headroles_run import masks, ROLES, SEEDS, run


def joint(model, a, batch, states, past, valid, baseline, idx, err, finish):
    roles = masks(batch, valid, idx)[:, :, :-1]
    result = {"base": baseline}
    for tag, parts in [
        ("terminal", ["terminal"]),
        ("endpoint", ["endpoint"]),
        ("both", ["terminal", "endpoint"]),
        ("periods", ["periods"]),
        ("sign", ["q_sign"]),
        ("prefix", ["prefix"]),
    ]:
        token = roles[:, [ROLES.index(p) for p in parts]].any(1)
        for label, heads in [
            ("selected", [0, 8]),
            ("others", [1, 2, 3, 4, 5, 6, 7, 9, 10, 11]),
            ("joint", list(range(12))),
        ]:
            use = torch.zeros(12, dtype=torch.bool, device="cuda")
            use[heads] = True
            mask = token[:, None, :, None] & use[None, :, None, None]
            for op in ["K", "V", "KV"]:
                x = states[6][0]
                for i in (6, 7):
                    kv = tuple(
                        torch.where(mask, z[idx], z) if c in op else z
                        for c, z in zip("KV", past[i])
                    )
                    x, _ = model.h[i](x, valid, kv)
                result[f"{op}:{tag}:{label}"] = finish(8, x)
    check = (baseline - finish(6, states[6][0])).abs().max().item()
    assert check < 0.001
    return list(result), torch.stack(list(result.values()), 1).cpu().numpy(), err, check


joint.filename = "-joint.csv"
if __name__ == "__main__":
    for seed in SEEDS:
        run(seed, sweep=joint)
