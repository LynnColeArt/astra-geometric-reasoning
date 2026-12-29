"""Counterfactual terminal routing with immutable prefix caches."""

import json
from pathlib import Path
import torch
import torch.nn.functional as F
from substitute import ROOT, model_for, rows, compile_routes, decode, prepare, encode, enc, answers


def clauses(prompt):
    # Identify candidate clauses by the property, without using the queried name.
    prop = prompt.split()[-1][:-1]
    found = []
    start = 0
    for i, line in enumerate(prompt.split(". ")[:-1]):
        ids = encode((" " if i else "") + line + ".")
        if line.split()[-1] == prop:
            assert line.split()[0] in ("Each", "No", "All")
            found.append((line.split()[1], line, start, start + len(ids)))
        start += len(ids)
    assert len(found) == 2
    for _, line, a, b in found:
        assert enc.decode(encode(prompt + "\n")[a:b]).strip() == line + "."
    return found


def polarity(line):
    return str(not (line.startswith("No ") or " is not " in line))


def run_last(model, x, mask, past, spans, mode="native", heads=None):
    # Reconstruct only the final query; preserve total mass on both terminals.
    masses = []
    updated = []
    for i, block in enumerate(model.h):
        n = len(x)
        q, k, v = (
            block.attn.c_attn(block.ln_1(x)).view(n, 1, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind()
        )
        k = torch.cat((past[i][0], k), 2)
        v = torch.cat((past[i][1], v), 2)
        updated.append((k, v))
        logit = ((q / 8) @ k.transpose(-1, -2)).squeeze(2).masked_fill(~mask[:, 0], -torch.inf)
        w = logit.softmax(-1)
        m = w @ spans.transpose(1, 2)
        masses.append(m)
        if mode != "native" and i in heads:
            h = heads[i]
            inside = spans.sum(1, keepdim=True)
            if mode == "block":
                w[:, h] = logit[:, h].masked_fill(inside.bool(), -torch.inf).softmax(-1)
            else:
                chosen = spans[:, int(mode == "foil") : int(mode == "foil") + 1].bool()
                within = logit[:, h].masked_fill(~chosen, -torch.inf).softmax(-1)
                w[:, h] = w[:, h] * (1 - inside) + within * m[:, h].sum(-1, keepdim=True)
        y = (w.unsqueeze(2) @ v).reshape(n, 1, 768)
        x = x + block.attn.c_proj(y)
        x = x + block.mlp.c_proj(F.gelu(block.mlp.c_fc(block.ln_2(x)), approximate="tanh"))
    z = model.ln_f(x)[:, 0]
    gap = F.linear(z, model.wte.weight[answers])
    return gap[:, 1] - gap[:, 0], torch.stack(masses, 1), updated


def trial(model, part, task, mode, panels):
    cs = [compile_routes(r["prompt"]) for r in part]
    rules = [clauses(r["prompt"]) for r in part]
    measurements = {}

    def inspect(active, emitted, width, x, mask, past):
        spans = torch.zeros(len(active), 2, mask.size(-1))
        picks = []
        for j, idx in enumerate(active):
            text = enc.decode(emitted[idx][:-1])
            word = text.strip().removesuffix(".").split(".")[-1].strip()
            pair = rules[idx]
            pick = next((k for k, c in enumerate(pair) if c[0] == word), None)
            picks.append(pick)
            for k, (_, _, a, b) in enumerate(pair):
                pad = width - len(cs[idx][0])
                spans[j, k, pad + a : pad + b] = 1
        ix = torch.tensor(active, device="cuda")
        args = (model, x[ix], mask[ix], [(k[ix], v[ix]) for k, v in past])
        spans = spans.cuda()
        gap, mass, _ = run_last(*args, spans)
        # Independently replay the final punctuation from the untouched earlier cache.
        last = torch.tensor(
            [emitted[j][-2] if len(emitted[j]) >= 2 else cs[j][0][-1] for j in active],
            device="cuda",
        )
        positions = mask[ix, 0, 0].sum(-1) - 2
        dot = (model.wte(last) + model.wpe(positions))[:, None]
        before = (
            model,
            dot,
            mask[ix, :, :, :-1],
            [(k[:, :, :-1], v[:, :, :-1]) for k, v in args[-1]],
        )
        _, early, cache = run_last(*before, spans[:, :, :-1])
        check = run_last(model, x[ix], mask[ix], cache, spans)[0]
        result = {"replay": gap, "check": check}
        if panels:
            chosen = torch.tensor([p == 1 for p in picks], device="cuda")
            ordered = torch.where(chosen[:, None, None], spans.flip(1), spans)
            for tag, heads in panels.items():
                for cond in ("route", "foil", "block"):
                    _, _, cache = run_last(*before, ordered[:, :, :-1], cond, heads)
                    result[tag + cond] = run_last(
                        model, x[ix], mask[ix], cache, ordered, cond, heads
                    )[0]
                    if tag == "all":
                        result["late" + cond] = run_last(*args, ordered, cond, heads)[0]
        values = torch.stack(list(result.values()), 1).tolist()
        for j, idx in enumerate(active):
            measurements[idx] = (
                picks[j],
                torch.stack((early[j], mass[j])).cpu(),
                dict(zip(result, values[j])),
            )

    out = decode(model, cs, prepare(model, cs), task, mode, False, inspect)
    return rules, measurements, out


@torch.inference_mode()
def calibrate():
    data = list(rows(ROOT / "dev.jsonl"))[:256]
    avg = []
    for seed in ("1701", "6019", "23887"):
        model = model_for("BTR-" + seed)
        rules, metrics, out = trial(model, data, "T", "first", {})
        diffs = []
        for idx, (pick, m, g) in metrics.items():
            assert str(g["replay"] > 0) == out[idx][1]
            if pick is not None:
                diffs.append(m[:, :, :, pick] - m[:, :, :, 1 - pick])
        d = torch.stack(diffs).mean(0)
        avg.append(d)
        print(
            seed,
            len(diffs),
            [
                (int(j) // 12, int(j) % 12, round(float(d[0].flatten()[j]), 3))
                for j in d[0].flatten().argsort(descending=True)[:12]
            ],
            flush=True,
        )
        del model
    Path("terminal_dev.json").write_text(json.dumps(torch.stack(avg).tolist()))


if __name__ == "__main__":
    calibrate()
