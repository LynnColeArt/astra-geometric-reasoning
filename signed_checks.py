"""Exploratory in-model transfers and literal replacement of the two output rows."""

from safetensors import safe_open
import numpy as np
import torch
import torch.nn.functional as F
import random
from signed_trace import SEEDS, ROOT, model_for, rows, batch_run, answers, margin, enc
from terminal_score import read
from pathlib import Path


def controls(model, period, final, z, history, mask, ans, p, metrics, sign):
    out = {}

    def compare(name, weight, bias=None):
        logits = F.linear(z, weight, bias)
        out[name] = logits[:, 1] - logits[:, 0]

    with safe_open("gpt2.safetensors", framework="pt") as f:
        compare("pretrained", f.get_tensor("wte.weight")[answers].cuda())
    original = model.wte.weight[answers]
    compare("original", original)
    compare("swapped", original.flip(0))
    for method in ("ridge", "direction"):
        w = p[method][-1]
        weight = torch.stack((-w / 2, w / 2))
        compare("literal_" + method, weight, -weight @ p["center"][-1])
        assert torch.equal(metrics[method][:, -1] > 0, out["literal_" + method] > 0)

    base = final[:, 9]
    v = p["direction"][21]
    amplitude = p["scale"][21]
    component = (base - p["center"][21]) @ v

    def test(delta):
        h = (base + delta)[:, None]
        for layer in (10, 11):
            h, _ = model.h[layer](h, mask, history[layer])
        return margin(model, model.ln_f(h)[:, 0])

    for mode, layer in [("direction", 7), ("direction", 8), ("ridge", 9)]:
        source = metrics[mode][:, layer].sign()
        out[f"transfer_{mode}_{layer}"] = test((source * amplitude - component)[:, None] * v)
    rng = torch.Generator(device="cuda").manual_seed(6019)
    for j in range(10):
        u = torch.randn(v.shape, device="cuda", generator=rng)
        u = F.normalize(u - (u @ v) * v, dim=0)
        out["orthogonal_" + str(j)] = test((sign * amplitude - component)[:, None] * u)
    return out


@torch.inference_mode()
def run(seed):
    name = "BTR-" + str(seed)
    model = model_for(name)
    fit = np.load(name + "-fit.npz")
    p = {k: torch.tensor(x, device="cuda") for k, x in fit.items()}
    data = list(rows(ROOT / "language.jsonl"))
    part = [
        data[4 * i + j]
        for i in random.Random(1701).sample(range(len(data) // 4), 64)
        for j in range(4)
    ]
    scores, out, ix = batch_run(model, part, "BTR", p, controls)
    old = read(Path(name + "-language-signed.csv"))
    assert all(
        enc.decode(ids) == r["generated"] and (pred or "") == r["pred"]
        for (ids, pred, _), r in zip(out, old, strict=True)
    )
    saved = np.load(name + "-language-signed.npz")
    for k in ("native", "ridge", "sign", "direction", "gold"):
        np.testing.assert_allclose(scores[k].cpu().numpy(), saved[k], atol=0.0001)
    np.savez_compressed(
        name + "-checks.npz", **{k: v.cpu().numpy() for k, v in scores.items() if k not in saved}
    )
    print(name, len(ix), flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        run(seed)
