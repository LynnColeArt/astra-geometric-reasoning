"""Test pooled period readers and clamp downstream branches to native outputs."""

import sys
import torch
import torch.nn.functional as F
import path_trace as pt

READERS = (5, 7, 9, 10)


def follow(model, p, a, history, mask, params, extra, source):
    # Construct two donor period caches. The rest of the token history is frozen.
    vec = params["direction"][7]
    base = p[:, 7]
    current = (base - params["center"][7]) @ vec
    amp = params["scale"][7]
    pair = torch.tensor([1.0, -1.0], device=p.device)
    dot = base[:, None] + (pair * amp - current[:, None])[:, :, None] * vec
    before = [tuple(t[:, :, :-1] for t in kv) for kv in history]
    valid = mask[:, :, :, :-2]
    edits = ["free", "four", "other", "block8", "later", "four_noMLP", "four_noAttn", "four_direct"]
    edits += [f"four_hold{i}.M" for i in range(8, 12)]
    edits += [f"four_hold{i}.{h}" for i in range(9, 12) for h in range(12)]
    tags = ["identity"] + [m + "_" + s for m in edits for s in ("plus", "minus")]
    tags += ["ablate3", "ablate3_noMLP", "ablate3_noAttn", "ablate3_direct", "ablate4"]
    tags += [f"ablate3_hold{i}.M" for i in range(8, 12)]
    tags += [f"ablate3_hold{i}.{h}" for i in range(9, 12) for h in range(12)]
    x = a[:, 7:8].expand(-1, len(tags), -1)
    for i in range(8, 12):
        block = model.h[i]
        dot, (dk, dv) = pt.step(block, dot, before[i], valid, None, None)
        # Donor index 0 preserves the corresponding clean key/value.
        index = torch.zeros(12, len(tags), dtype=torch.long)
        retain = torch.zeros(12, len(tags), dtype=torch.bool)
        hold_mlp = torch.zeros(len(tags), dtype=torch.bool)
        for j, t in enumerate(tags):
            for h in range(12):
                reader = i == 8 and h in READERS
                if t.startswith(("free", "four", "other", "block8", "later")):
                    use = (
                        t.startswith("free")
                        or (reader and t.startswith("four"))
                        or (not reader and t.startswith("other"))
                        or (i == 8 and t.startswith("block8"))
                        or (i > 8 and t.startswith("later"))
                    )
                    if use:
                        index[h, j] = 1 if t.endswith("_plus") else 2
                if i > 8:
                    retain[h, j] = "noAttn" in t or "direct" in t or f"hold{i}.{h}" in t.split("_")
            hold_mlp[j] = "noMLP" in t or "direct" in t or f"hold{i}.M" in t
        index = index.cuda()
        h = torch.arange(12, device=p.device)[:, None]
        kp, vp = [
            torch.cat((native[:, :, -1:], donor), 2)[:, h, index]
            for native, donor in zip(history[i], (dk, dv))
        ]
        b, n, _ = x.shape
        q, k, v = (
            block.attn.c_attn(block.ln_1(x)).view(b, n, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind()
        )
        key, val = before[i]
        scores = ((q / 8) @ key.transpose(-1, -2)).masked_fill(~valid, -torch.inf)
        logits = torch.cat(
            [scores, ((q / 8) * kp).sum(-1, keepdim=True), ((q / 8) * k).sum(-1, keepdim=True)], -1
        )
        w = logits.softmax(-1)
        y = w[..., :-2] @ val + w[..., -2:-1] * vp + w[..., -1:] * v
        if i == 8:
            y[:, 3, [j for j, t in enumerate(tags) if t.startswith("ablate3")]] = 0
            y[:, list(READERS), tags.index("ablate4")] = 0
        y = torch.where(retain.cuda()[None, :, :, None], y[:, :, :1], y)
        x = x + block.attn.c_proj(y.transpose(1, 2).reshape(b, n, 768))
        mlp = block.mlp.c_proj(F.gelu(block.mlp.c_fc(block.ln_2(x)), approximate="tanh"))
        x = x + torch.where(hold_mlp.cuda()[None, :, None], mlp[:, :1], mlp)
    return pt.margin(model, model.ln_f(x)), tags


if __name__ == "__main__":
    with torch.inference_mode():
        for split in sys.argv[1:]:
            for seed in pt.SEEDS:
                pt.run(seed, split, 7, follow, "follow")
