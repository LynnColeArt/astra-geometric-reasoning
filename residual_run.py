"""Answer-only interchange on fixed-length property-first sign reversals."""

import csv
import torch
import torch.nn.functional as F
from routing_run import (
    trace,
    grid,
    TARGET,
    answers,
    SEEDS,
    model_for,
    load,
    global_copy,
    read,
    guard,
    rows,
    key,
    fingerprint,
)


def experiment(model, original, a, batch, followup=False, sweep=None):
    start = []
    handle = model.h[0].register_forward_pre_hook(
        lambda mod, args: start.append(args[0][:, -1:].clone())
    )
    try:
        pre, dots, valid, cache, err = trace(model, a, batch)
    finally:
        handle.remove()
    b, n = pre.shape[:2]
    idx = torch.arange(b, device="cuda") ^ 2
    assert torch.equal(start[0], start[0][idx]) and torch.equal(valid, valid[idx])
    heads = list(TARGET)
    ln = model.h[8].ln_1(pre)
    k, v = cache[8]
    base = original.attn.c_attn(ln).view(b, n, 3, 12, 64)[:, :, 1].transpose(1, 2)
    k = torch.where(dots[:, None, :, None], base, k)
    q = model.h[8].attn.c_attn(ln[:, -1:]).view(b, 1, 3, 12, 64)[:, :, 0].transpose(1, 2)
    later = [tuple(u[:, :, :-1] for u in kv) for kv in cache[9:]]
    ref = a.p(model, (pre[:, -1:], ln, q, k, v, valid, later))

    def adapt(letter, t, x):
        z = t.clone()
        z[:, heads] += a.p.ops[letter](x).reshape(b, -1, 4, 64).transpose(1, 2)
        return z

    past = [tuple(u[:, :, :-1] for u in kv) for kv in cache]
    past[8] = (adapt("K", k, ln)[:, :, :-1], adapt("V", v, ln)[:, :, :-1])

    def attention(i, x, donor=False):
        block = model.h[i]
        norm = block.ln_1(x)
        q, k, v = block.attn.c_attn(norm).view(b, 1, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind()
        if i == 8:
            q, k, v = [adapt(c, t, norm) for c, t in zip("QKV", (q, k, v))]
        pk, pv = past[i]
        if donor:
            pk, pv = pk[idx], pv[idx]
        y = F.scaled_dot_product_attention(
            q, torch.cat([pk, k], 2), torch.cat([pv, v], 2), attn_mask=valid
        )
        z = block.attn.c_proj(y.reshape(b, 1, 768))
        if i == 8:
            z = z + a.p.ops["O"](y[:, heads].reshape(b, 1, 256))
        return z

    def mlp(i, h):
        block = model.h[i]
        return block.mlp.c_proj(F.gelu(block.mlp.c_fc(block.ln_2(h)), approximate="tanh"))

    def finish(i, x):
        for j in range(i, 12):
            if j == 8:
                h = x + attention(j, x)
                x = h + mlp(j, h)
            else:
                x, _ = model.h[j](x, valid, past[j])
        z = F.linear(model.ln_f(x[:, 0]), model.wte.weight[answers])
        return z[:, 1] - z[:, 0]

    x = start[0]
    states = []
    for i in range(12):
        att = attention(i, x)
        h = x + att
        m = mlp(i, h)
        states.append((x, att, h, m))
        x = h + m
    baseline = finish(12, x)
    assert (baseline - (ref[:, 1] - ref[:, 0])).abs().max() < 0.001
    if sweep is not None:
        return sweep(model, a, batch, states, past, valid, baseline, idx, err, finish)
    result = {"base": baseline, "pre0": finish(0, start[0][idx])}
    if followup:
        for tag, subset in [
            ("pair", {6, 7}),
            ("outside", set(range(12)) - {6, 7}),
            ("full", set(range(12))),
        ]:
            x = start[0]
            for i in range(12):
                h = x + attention(i, x, i in subset)
                x = h + mlp(i, h)
            result[tag] = finish(12, x)
        check = (baseline[idx] - result["full"]).abs().max().item()
        assert check < 0.001
        return list(result), torch.stack(list(result.values()), 1).cpu().numpy(), err, check
    for i, (x, att, h, m) in enumerate(states):

        def mid(state):
            return finish(i + 1, state + mlp(i, state))

        # Post i is also the pre i+1 interchange. All downstream prefix states stay recipient.
        result[f"post{i}"] = finish(i + 1, (h + m)[idx])
        result[f"att{i}"] = mid(x + att[idx])
        result[f"mlp{i}"] = finish(i + 1, h + m[idx])
        result[f"joint{i}"] = finish(i + 1, x + att[idx] + m[idx])
        result[f"prefix{i}"] = mid(x + attention(i, x, True))
        # Restore one recipient update in the donor block trajectory.
        result[f"restoreA{i}"] = mid(x[idx] + att)
        result[f"restoreM{i}"] = finish(i + 1, h[idx] + m)
        result[f"self{i}"] = finish(i + 1, h + m)
    assert (baseline[idx] - result["post11"]).abs().max() < 0.001
    check = max(
        (baseline - result[k]).abs().max().item()
        for k in result
        if k.startswith("self") or k == "pre0"
    )
    assert check < 0.001
    return list(result), torch.stack(list(result.values()), 1).cpu().numpy(), err, check


@torch.no_grad()
def run(seed, followup=False, sweep=None):
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    original = model.h[8]
    model.h[8] = global_copy(model, load(name, "traversal"))
    a, _ = read(name, "isolated")
    with open(name + "-factorial.csv") as f:
        gaps = {
            key(r): float(r["gap"])
            for r in csv.DictReader(f)
            if r["stop"] == "oracle" and int(r["exact"])
        }
    ref = {key(r): r for r in rows("adapt-test.jsonl")}
    data = []
    for (i, g, f, s), r in ref.items():
        if g != "property_first" or f or any((i, g, u, s) not in gaps for u in (0, 1)):
            continue
        cells = list(grid(r))
        for u in (0, 1):
            k = i, g, u, s
            cell = cells[1 + ref[k]["gold"]]
            assert cell["prompt"] == ref[k]["prompt"] and cell["proof"] == ref[k]["proof"]
            cell["expected"] = gaps[k]
        data.extend(cells)
    with open(name + "-routing.csv") as f:
        old = {
            (int(r["graph"]), int(r["subject"]), int(r["q"]), int(r["d"])): float(r["base"])
            for r in csv.DictReader(f)
            if r["grammar"] == "property_first"
        }
    assert len(data) == len(old)
    delta = error = control = 0
    with open(
        name + (sweep.filename if sweep else "-pair.csv" if followup else "-residual.csv"), "w"
    ) as f:
        w = csv.writer(f, lineterminator="\n")
        for i in range(0, len(data), 64):
            guard()
            batch = data[i : i + 64]
            columns, values, err, check = experiment(model, original, a, batch, followup, sweep)
            error = max(error, err)
            control = max(control, check)
            if not i:
                w.writerow(["graph", "grammar", "subject", "q", "d", *columns])
            for j, (r, z) in enumerate(zip(batch, values, strict=True)):
                prior = old.pop((r["graph"], r["subject"], r["gold"], j % 2))
                delta = max(delta, abs(float(z[0]) - prior))
                assert delta < 0.001 and (z[0] > 0) == (prior > 0)
                if "expected" in r:
                    delta = max(delta, abs(float(z[0]) - r["expected"]))
                    assert delta < 0.001 and (z[0] > 0) == (r["expected"] > 0)
                w.writerow([r["graph"], r["grammar"], r["subject"], r["gold"], j % 2, *z])
            if i % 128 == 0:
                print(name, i, len(data), delta, error)
    model.h[8] = original
    assert before == fingerprint(model)
    assert not old
    print(name, len(data), delta, error, control)
    print(name, "frozen", before)


if __name__ == "__main__":
    for seed in SEEDS:
        run(seed)
