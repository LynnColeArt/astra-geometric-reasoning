"""Layerwise sign readout and causal edits to a frozen proof's two final positions."""

import csv
import random
import numpy as np
import torch
import torch.nn.functional as F
from lg_adapter import Surface, probe, SEEDS
from substitute import (
    ROOT,
    model_for,
    guard,
    rows,
    compile_routes,
    decode,
    prepare,
    answers,
    encode,
    enc,
    STOP,
    DOT,
)
from terminal_eval import clauses, polarity
from terminal_run import HEADS


class CachedTrace(probe.Trace):
    def __init__(self, model, mask, past):
        super().__init__(Surface(model), None, None, False)
        self.mask = mask
        self.past = past
        self.residual = []

    def attention(self, i):
        def capture(module, args, out):
            q, k, v = out.view(len(out), 1, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind()
            k = torch.cat((self.past[i][0], k), 2)
            v = torch.cat((self.past[i][1], v), 2)
            w = ((q / 8) @ k.transpose(-1, -2)).masked_fill(~self.mask, -torch.inf).softmax(-1)
            self.expected = (w @ v).reshape(len(out), 1, 768)
            self.rows[i] = w[:, :, 0]

        return capture

    def read(self, model, x):
        with self:
            for block in model.h:
                self.handles.append(
                    block.register_forward_hook(
                        lambda module, args, out: self.residual.append(out[0][:, 0])
                    )
                )
            z = self.net((x, self.mask, self.past))
        self.error = torch.stack(self.errors).max()
        assert len(self.errors) == 12
        return torch.stack(self.residual, 1), z[:, 0], self.net.cache


def margin(model, z):
    v = F.linear(z, model.wte.weight[answers])
    return v[..., 1] - v[..., 0]


def fit(x, y):
    # Rows of x are calibration prompts. Separate direction at each position/layer.
    xx = x.transpose(0, 1).double()
    pos, neg = xx[:, y > 0].mean(1), xx[:, y < 0].mean(1)
    center = (pos + neg) / 2
    direction = F.normalize(pos - neg, dim=-1)
    scale = (pos - neg).norm(dim=-1) / 2

    def ridge(target):
        features = xx - xx.mean(1, keepdim=True)
        gram = features @ features.transpose(1, 2)
        reg = gram.diagonal(dim1=1, dim2=2).mean(1) * 0.1
        gram.diagonal(dim1=1, dim2=2).add_(reg[:, None])
        coef = torch.linalg.solve(
            gram, (target.double() - target.double().mean()).expand(len(xx), -1).unsqueeze(-1)
        )
        return (features.transpose(1, 2) @ coef).squeeze(-1)

    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(1701))
    return {
        k: v.float()
        for k, v in dict(
            center=center, direction=direction, scale=scale, ridge=ridge(y), shuffled=ridge(y[perm])
        ).items()
    }


def readouts(x, params):
    d = x - params["center"]
    return {key: (d * params[key]).sum(-1) for key in ("direction", "ridge", "shuffled")}


def intervene(model, state, past, mask, answer, params, sign, period):
    # Edit one raw residual component, then replay the remaining frozen network.
    layer = 7 if period else 9
    slot = layer if period else 12 + layer
    vec = params["direction"][slot]
    base = state[:, layer]
    value = (base - params["center"][slot]) @ vec
    target = sign * params["scale"][slot]
    rng = torch.Generator(device="cuda").manual_seed(1701 + slot)
    other = torch.randn(vec.shape, device="cuda", generator=rng)
    other = F.normalize(other - (other @ vec) * vec, dim=0)
    edits = {
        "identity": 0 * vec,
        "write": (target - value)[:, None] * vec,
        "inverse": (-target - value)[:, None] * vec,
        "erase": -value[:, None] * vec,
        "reflect": -2 * value[:, None] * vec,
        "random": (target - value)[:, None] * other,
    }
    metrics = {}
    for name, change in edits.items():
        x = (base + change)[:, None]
        cache = list(past)
        for i in range(layer + 1, 12):
            if period:
                old = tuple(t[:, :, :-1] for t in past[i])
                x, cache[i] = model.h[i](x, mask[:, :, :, :-1], old)
            else:
                x, _ = model.h[i](x, mask, past[i])
        z = model.run(answer, mask, cache)[0][:, 0] if period else model.ln_f(x)[:, 0]
        metrics[name] = margin(model, z)
    return metrics


def batch_run(model, data, arm, params, extra=None):
    cs = [compile_routes(r["prompt"]) for r in data]
    expected = [
        sum([encode(" " + w + ".") for w in r["proof"][int(arm == "TR") : -1]], []) + [STOP]
        for r in data
    ]
    rules = [clauses(r["prompt"]) for r in data]
    collected = []

    def observe(active, emitted, width, x, mask, past):
        keep = [j for j in active if emitted[j] == expected[j]]
        if not keep:
            return
        idx = torch.tensor(keep, device="cuda")
        padding = width - np.array([len(cs[j][0]) for j in keep])
        spans = torch.zeros(len(keep), 2, mask.size(-1) - 1)
        for i, j in enumerate(keep):
            for k, (_, _, a, b) in enumerate(rules[j]):
                spans[i, k, padding[i] + a : padding[i] + b] = 1
        ans = x[idx]
        valid = mask[idx]
        history = [(k[idx], v[idx]) for k, v in past]
        before = [(k[:, :, :-1], v[:, :, :-1]) for k, v in history]
        dot = (model.wte.weight[DOT] + model.wpe(valid[:, 0, 0].sum(-1) - 2))[:, None]
        a = CachedTrace(model, valid[:, :, :, :-1], before)
        period, _, cache = a.read(model, dot)
        b = CachedTrace(model, valid, history)
        final, z, _ = b.read(model, ans)
        raw = torch.cat([period, final], 1)
        features = torch.cat((raw, z[:, None]), 1)
        votes = sum(a.rows[layer][:, h] for layer, h in HEADS)
        choice = (spans.cuda() @ votes[:, :, None]).squeeze(-1).argmax(1).tolist()
        sign = torch.tensor(
            [1.0 if polarity(rules[j][k][1]) == "True" else -1.0 for j, k in zip(keep, choice)],
            device="cuda",
        )
        metrics = {
            "native": margin(model, z),
            "lens": margin(model, model.ln_f(raw)),
            "error": torch.maximum(a.error, b.error).expand(len(keep)),
            "sign": sign,
            "gold": torch.tensor(
                [1 if data[j]["gold"] == "True" else -1 for j in keep], device="cuda"
            ),
        }
        if params is None:
            metrics["features"] = features
        else:
            metrics.update(readouts(features, params))
            if extra is not None:
                metrics.update(
                    extra(model, period, final, z, history, valid, ans, params, metrics, sign)
                )
            else:
                for name, state, is_dot in [("period", period, True), ("answer", final, False)]:
                    for key, g in intervene(
                        model, state, history, valid, ans, params, sign, is_dot
                    ).items():
                        metrics[name + "_" + key] = g
        metrics["row"] = torch.tensor(keep, device="cuda")
        collected.append(metrics)

    out = decode(model, cs, prepare(model, cs), "T", "first", False, observe)
    merged = {k: torch.cat([m[k] for m in collected]) for k in collected[0]}
    order = merged["row"].argsort()
    merged = {k: v[order] for k, v in merged.items()}
    ix = merged.pop("row").tolist()
    assert ix == [j for j, (ids, p, calls) in enumerate(out) if ids == expected[j]]
    assert [str(bool(g > 0)) for g in merged["native"].tolist()] == [out[j][1] for j in ix]
    assert merged["error"].max() < 0.001
    for key in ("period_identity", "answer_identity"):
        if key in merged:
            torch.testing.assert_close(merged[key], merged["native"], rtol=1e-4, atol=0.001)
    return merged, out, ix


@torch.inference_mode()
def run(arm, seed):
    name = f"{arm}-{seed}"
    model = model_for(name)
    dev = list(rows(ROOT / "dev.jsonl"))[:256]
    train, _, _ = batch_run(model, dev, arm, None)
    params = fit(train["features"], train["gold"])
    np.savez_compressed(
        name + "-fit.npz",
        **{k: v.cpu().numpy() for k, v in params.items()},
        labels=train["gold"].cpu().numpy(),
    )
    print(name, "fit", len(train["gold"]), flush=True)
    for split, n in (
        [("language", 64), ("primary", 128), ("depth", 128)] if arm == "BTR" else [("primary", 64)]
    ):
        data = list(rows(ROOT / (split + ".jsonl")))
        subset = [
            data[4 * i + j]
            for i in random.Random(1701).sample(range(len(data) // 4), n)
            for j in range(4)
        ]
        records = []
        chunks = []
        for start in range(0, len(subset), 256):
            guard()
            batch = subset[start : start + 256]
            scores, out, ix = batch_run(model, batch, arm, params)
            chunks.append(scores)
            for j, (ids, pred, calls) in enumerate(out):
                records.append(
                    [
                        batch[j]["group"],
                        batch[j]["variant"],
                        enc.decode(ids),
                        pred,
                        calls,
                        int(j in ix),
                    ]
                )
        path = name + "-" + split + "-signed"
        with open(path + ".csv", "x") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow("group variant generated pred calls exact".split())
            writer.writerows(records)
        metrics = {k: torch.cat([c[k] for c in chunks]).cpu().numpy() for k in chunks[0]}
        np.savez_compressed(path + ".npz", **metrics)
        print(name, split, len(metrics["gold"]), metrics["error"].max(), flush=True)


if __name__ == "__main__":
    for arm in ("BTR", "TR"):
        for seed in SEEDS:
            run(arm, seed)
