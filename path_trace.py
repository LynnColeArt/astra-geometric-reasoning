"""Batched counterfactual paths across final-period and Answer residuals."""

import random
import sys
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from signed_trace import model_for, batch_run, margin, guard, enc, SEEDS, ROOT, rows
from terminal_score import read


def nodes(prefix, start, end):
    return [f"{prefix}{i}.{h}" for i in range(start, end) for h in [*range(12), "M"]]


def step(block, x, history, mask, period, ablate):
    # Trials share the fixed prompt and proof cache; each has its own last keys.
    b, n, _ = x.shape
    q, k, v = block.attn.c_attn(block.ln_1(x)).view(b, n, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind()
    key, val = history
    scores = (q / 8) @ key.transpose(-1, -2)
    scores.masked_fill_(~mask, -torch.inf)
    pairs = [(k, v)] if period is None else [period, (k, v)]
    logits = torch.cat([scores] + [((q / 8) * a).sum(-1, keepdim=True) for a, _ in pairs], dim=-1)
    w = logits.softmax(-1)
    y = w[..., : key.shape[2]] @ val
    for j, (_, value) in enumerate(pairs):
        y += w[..., key.shape[2] + j, None] * value
    if ablate is not None:
        heads = torch.arange(12, device=x.device)
        y[:, heads, heads + ablate] = 0
    x = x + block.attn.c_proj(y.transpose(1, 2).reshape(b, n, 768))
    mlp = block.mlp.c_proj(F.gelu(block.mlp.c_fc(block.ln_2(x)), approximate="tanh"))
    if ablate is not None:
        mlp[:, ablate + 12] = 0
    return x + mlp, (k, v)


def path_names(source):
    base = (
        ["identity"]
        + nodes("P", 7, 11)
        + ["plus", "minus", "erase", "reflect", "randomplus", "randomminus"]
    )
    answer = nodes("A", 7, 12)
    edges = nodes("A", source + 1, 12)
    edges = [e for e in edges if not e.endswith("M")]
    return base, answer, [f"{s}>{e}" for s in ("plus", "minus") for e in edges]


def chunk(model, p, a, history, mask, params, extra, source):
    base, answer, edges = path_names(source)
    extra = list(extra)
    names = base + answer + edges + extra
    prefix = [tuple(t[:, :, :-1] for t in layer) for layer in history]
    valid = mask[:, :, :, :-2]
    # After block 11 the period cannot influence another block at Answer.
    x = p[:, 6:7].expand(-1, len(base), -1)
    sources = {}
    for i in range(7, 12):
        x, sources[i] = step(
            model.h[i], x, prefix[i], valid, None, 1 + 13 * (i - 7) if i < 11 else None
        )
        if i == source:
            d = params["direction"][source]
            native = x[:, 0]
            value = (native - params["center"][source]) @ d
            amp = params["scale"][source]
            rng = torch.Generator(device=x.device).manual_seed(1701)
            u = torch.randn(768, device=x.device, generator=rng)
            u = F.normalize(u - (u @ d) * d, dim=0)
            for label, change in [
                ("plus", (amp - value)[:, None] * d),
                ("minus", (-amp - value)[:, None] * d),
                ("erase", -value[:, None] * d),
                ("reflect", -2 * value[:, None] * d),
                ("randomplus", amp * u),
                ("randomminus", -amp * u),
            ]:
                x[:, base.index(label)] = native + change
    x = a[:, 6:7].expand(-1, len(names), -1)
    h = torch.arange(12, device=x.device)[:, None]
    for i in range(7, 12):
        # Only the specified head receives the donor period K/V. All other
        # cross-token edges retain their original K/V. Descendants run freely.
        idx = torch.zeros(12, len(names), dtype=torch.long)
        idx[:, : len(base)] = torch.arange(len(base))
        for j, tag in enumerate(edges + extra, len(base) + len(answer)):
            donor, receiver = tag.split(">")
            for dest in receiver.split("+"):
                layer, head = dest[1:].split(".")
                if int(layer) == i:
                    idx[int(head), j] = base.index(donor)
        idx = idx.cuda()
        kv = tuple(t[:, h, idx] for t in sources[i])
        x, _ = step(model.h[i], x, prefix[i], valid, kv, len(base) + 13 * (i - 7))
    return margin(model, model.ln_f(x)), names


def run(seed, split, source=8, runner=chunk, suffix=None):
    extra = [f"{node}>A8.3" for node in nodes("P", 7, 8)] if source == 7 else []
    name = f"BTR-{seed}"
    model = model_for(name)
    params = {k: torch.tensor(v, device="cuda") for k, v in np.load(name + "-fit.npz").items()}
    data = list(rows(ROOT / (split + ".jsonl")))
    n = 64 if split == "language" else 128
    subset = [
        data[4 * i + j]
        for i in random.Random(1701).sample(range(len(data) // 4), n)
        for j in range(4)
    ]
    tag = name + "-" + split
    archive = read(Path(tag + "-signed.csv"))
    names = []

    def trace(model, period, final, z, history, mask, ans, params, metrics, sign):
        batches = []
        for j in range(0, len(z), 24):
            sl = slice(j, j + 24)
            result, labels = runner(
                model,
                period[sl],
                final[sl],
                [(k[sl], v[sl]) for k, v in history],
                mask[sl],
                params,
                extra,
                source,
            )
            names[:] = labels
            batches.append(result)
        return {"path": torch.cat(batches)}

    results = []
    for j in range(0, len(subset), 256):
        guard()
        metrics, out, ix = batch_run(model, subset[j : j + 256], "BTR", params, trace)
        for (ids, pred, calls), r in zip(out, archive[j : j + 256], strict=True):
            assert (
                enc.decode(ids) == r["generated"]
                and (pred or "") == r["pred"]
                and calls == int(r["calls"])
            )
        assert ix == [k for k, r in enumerate(archive[j : j + 256]) if int(r["exact"])]
        results.append(metrics["path"].cpu().numpy())
    values = np.concatenate(results)
    ref = np.load(tag + "-signed.npz")
    np.testing.assert_allclose(values[:, 0], ref["native"], atol=0.001)
    assert np.array_equal(values[:, 0] > 0, ref["native"] > 0)
    assert np.isfinite(values).all()
    print(tag, values.shape, abs(values[:, 0] - ref["native"]).max(), flush=True)
    np.savez_compressed(
        tag + "-" + (suffix or ("edges" if extra else "paths")) + ".npz", values=values, names=names
    )


if __name__ == "__main__":
    with torch.inference_mode():
        for split in sys.argv[1:]:
            if split.startswith("--"):
                continue
            for s in SEEDS:
                run(s, split, 7 if "--early" in sys.argv else 8)
