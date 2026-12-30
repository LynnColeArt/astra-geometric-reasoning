"""Cross terminal signs on verified paths, then interchange block 8 activations."""

import csv
import re
import torch
import torch.nn.functional as F
from adapter_data import FORMS
from boundary_trace import layout
from corpus import answers
from four_adapter import TARGET, CONTROL
from lg_adapter import Surface, Trace
from dual_eval import SEEDS, model_for, load, global_copy, read, guard, rows, key, fingerprint


def grid(r):
    lines = r["prompt"].split(". ")
    forms = FORMS[r["grammar"]]
    prop = lines[-1].split()[-1][:-1]
    roles = {}
    for i, line in enumerate(lines):
        for j, form in enumerate(forms):
            m = re.fullmatch(form.format(c=r"(\w+)", p=prop), line)
            if m:
                role = int(m[1] != r["proof"][-1])
                assert role not in roles
                roles[role] = (i, m[1], 1 - j)
    assert len(roles) == 2 and roles[0][2] == r["gold"] != roles[1][2]
    for q, d in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        edited = lines.copy()
        for role, y in enumerate((q, d)):
            i, c, _ = roles[role]
            edited[i] = forms[1 - y].format(c=c, p=prop)
        yield dict(r, prompt=". ".join(edited), gold=q)


def trace(model, a, batch):
    seqs, marks = zip(*(layout(r) for r in batch))
    n = max(map(len, seqs))
    ids = torch.tensor([[0] * (n - len(s)) + s for s in seqs], device="cuda")
    t = torch.arange(n, device="cuda")
    pos = t[None, :] - torch.tensor([n - len(s) for s in seqs], device="cuda")[:, None]
    valid = (pos >= 0)[:, None, None, :]
    mask = valid & (t[:, None] >= t[None, :])[None, None]
    dots = torch.tensor(
        [[j in m for j in range(len(s) - n, len(s))] for s, m in zip(seqs, marks)], device="cuda"
    )
    assert dots[:, -2].all()
    x = model.wte(ids) + model.wpe(pos.clamp_min(0)) + dots[:, :, None] * a.d
    x[:, -2] += a.t - a.d
    net = Surface(model)
    pre = []
    with Trace(net, mask) as tr:
        tr.handles.append(
            model.h[7].register_forward_hook(lambda mod, args, out: pre.append(out[0]))
        )
        net((x, mask, None))
    err = torch.stack(tr.errors).max().item()
    assert len(tr.errors) == 12 and err < 0.001
    return pre[0], dots, valid, net.cache, err


def experiment(model, original, a, batch):
    pre, dots, valid, cache, err = trace(model, a, batch)
    b, n = pre.shape[:2]
    block = model.h[8]
    heads = list(TARGET)
    ln = block.ln_1(pre)
    q = block.attn.c_attn(ln[:, -1:]).view(b, 1, 3, 12, 64)[:, :, 0].transpose(1, 2)
    k, v = cache[8]
    base = original.attn.c_attn(ln).view(b, n, 3, 12, 64)[:, :, 1].transpose(1, 2)
    k = torch.where(dots[:, None, :, None], base, k)
    later = [tuple(u[:, :, :-1] for u in kv) for kv in cache[9:]]
    ref = a.p(model, (pre[:, -1:], ln, q, k, v, valid, later))

    def adapt(letter, state, x):
        z = state.clone()
        z[:, heads] += a.p.ops[letter](x).reshape(b, -1, 4, 64).transpose(1, 2)
        return z

    q = adapt("Q", q, ln[:, -1:])
    k = adapt("K", k, ln)
    v = adapt("V", v, ln)
    attn = F.scaled_dot_product_attention
    y = attn(q, k, v, attn_mask=valid)

    def finish(out, past=later):
        h = pre[:, -1:] + block.attn.c_proj(out.transpose(1, 2).reshape(b, 1, 768))
        h = h + a.p.ops["O"](out[:, heads].reshape(b, 1, 256))
        h = h + block.mlp.c_proj(F.gelu(block.mlp.c_fc(block.ln_2(h)), approximate="tanh"))
        for layer, kv in zip(model.h[9:], past, strict=True):
            h, _ = layer(h, valid, kv)
        z = F.linear(model.ln_f(h[:, 0]), model.wte.weight[answers])
        return z[:, 1] - z[:, 0]

    baseline = finish(y)
    assert (baseline - (ref[:, 1] - ref[:, 0])).abs().max() < 0.0005
    result = {"base": baseline}

    def terminal(idx):
        # Propagate the donor residual through the terminal token's own causal
        # path and the isolated verdict attention, leaving earlier tokens fixed.
        state = pre[idx, -2:-1]
        norm = block.ln_1(state)
        kt = original.attn.c_attn(norm).view(b, 1, 3, 12, 64)[:, :, 1].transpose(1, 2)
        past = []
        for i in range(8, 12):
            state, kv = model.h[i](
                state, valid[:, :, :, :-1], tuple(z[:, :, :-2] for z in cache[i])
            )
            if i == 8:
                kt = adapt("K", kt, norm)
                vt = adapt("V", kv[1][:, :, -1:], norm)
            else:
                past.append(kv)
        kk, vv = k.clone(), v.clone()
        kk[:, :, -2:-1] = kt
        vv[:, :, -2:-1] = vt
        return finish(attn(q, kk, vv, attn_mask=valid), past)

    indices = torch.arange(b, device="cuda")
    assert (terminal(indices) - baseline).abs().max() < 0.001
    for role, bit in [("query", 2), ("distractor", 1)]:
        idx = indices ^ bit
        prefix = role + "_"
        result[prefix + "terminal"] = terminal(idx)
        same = (valid == valid[idx]).flatten(1).all(1)
        result[prefix + "aligned"] = same.float()
        dk, dv = k[idx], v[idx]

        def swap(x, donor, subset):
            out = x.clone()
            out[:, subset] = donor[:, subset]
            return out

        for label, subset in [
            ("all", heads),
            *[(str(h), [h]) for h in heads],
            ("control", list(CONTROL)),
        ]:
            result[prefix + "O" + label] = finish(swap(y, y[idx], subset))
            if label == "control":
                continue
            qs = q[:, subset]

            def patch(tag, ks, vs, mask=valid):
                out = y.clone()
                out[:, subset] = attn(qs, ks, vs, attn_mask=mask)
                val = finish(out)
                if tag in ("K", "V"):
                    val = val.masked_fill(~same, torch.nan)
                result[prefix + tag + label] = val

            ks, vs = k[:, subset], v[:, subset]
            kd, vd = dk[:, subset], dv[:, subset]
            patch("KV", kd, vd, valid[idx])
            patch("K", kd, vs)
            patch("V", ks, vd)
            tk, tv = ks.clone(), vs.clone()
            tk[:, :, -2] = kd[:, :, -2]
            tv[:, :, -2] = vd[:, :, -2]
            patch("termK", tk, vs)
            patch("termV", ks, tv)
    return list(result), torch.stack(list(result.values()), 1).cpu().numpy(), err


@torch.no_grad()
def run(seed):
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
        if f or any((i, g, u, s) not in gaps for u in (0, 1)):
            continue
        cells = list(grid(r))
        for u in (0, 1):
            k = i, g, u, s
            cell = cells[1 + ref[k]["gold"]]
            assert cell["prompt"] == ref[k]["prompt"] and cell["proof"] == ref[k]["proof"]
            cell["expected"] = gaps[k]
        data.extend(cells)
    delta = error = 0
    with open(name + "-routing.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        for i in range(0, len(data), 64):
            guard()
            batch = data[i : i + 64]
            columns, values, err = experiment(model, original, a, batch)
            error = max(error, err)
            if not i:
                w.writerow(["graph", "grammar", "subject", "q", "d", *columns])
            for j, (r, z) in enumerate(zip(batch, values, strict=True)):
                if "expected" in r:
                    delta = max(delta, abs(float(z[0]) - r["expected"]))
                    assert delta < 0.001 and (z[0] > 0) == (r["expected"] > 0)
                w.writerow([r["graph"], r["grammar"], r["subject"], r["gold"], j % 2, *z])
            if i % 512 == 0:
                print(name, i, len(data), delta, error)
    model.h[8] = original
    assert before == fingerprint(model)
    print(name, len(data), delta, error)
    print(name, "frozen", before)


if __name__ == "__main__":
    for seed in SEEDS:
        run(seed)
