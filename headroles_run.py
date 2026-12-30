"""Interchange role-specific K, V and weighted output streams in blocks 6 and 7."""

import torch
import torch.nn.functional as F
from corpus import encode, answers
from boundary_trace import layout
from four_adapter import TARGET, DELIMITER
from residual_run import run, SEEDS

PARTS = [
    "q_sign",
    "q_category",
    "q_frame",
    "d_sign",
    "d_category",
    "d_frame",
    "edges",
    "facts",
    "question",
    "steps",
    "periods",
    "endpoint",
    "terminal",
    "answer",
]
ROLES = PARTS + ["q_rule", "d_rule", "prefix", "all"]


def partition(r):
    ids = []
    labels = []

    def add(text, role):
        tokens = encode(text)
        ids.extend(tokens)
        labels.extend([PARTS.index(role)] * len(tokens))

    for line in r["prompt"].split(". "):
        lead = " " if ids else ""
        if line.startswith("Being "):
            _, prop, _, sign, _, _, cat = line.split()
            role = "q" if cat == r["proof"][-1] else "d"
            add(lead + "Being " + prop + " is", role + "_frame")
            add(" " + sign, role + "_sign")
            add(" for a", role + "_frame")
            add(" " + cat, role + "_category")
            add(".", role + "_frame")
        elif line.startswith("True or false:"):
            add(lead + line + "\n", "question")
        else:
            add(lead + line + ".", "edges" if line.startswith("All ") else "facts")
    for i, c in enumerate(r["proof"]):
        last = i == len(r["proof"]) - 1
        add(" " + c, "endpoint" if last else "steps")
        add(".", "terminal" if last else "periods")
    ids.extend(DELIMITER)
    labels.extend([PARTS.index("answer")] * len(DELIMITER))
    assert ids == layout(r)[0] and set(labels) == set(range(len(PARTS)))
    return ids, labels


def masks(batch, valid, idx):
    b, _, _, n = valid.shape
    data = [partition(r) for r in batch]
    tokens, roles = [
        torch.tensor([[-1] * (n - len(x)) + x for x in field], device="cuda")
        for field in zip(*data)
    ]
    assert torch.equal(roles, roles[idx]) and torch.equal(tokens != tokens[idx], roles == 0)
    parts = roles[:, None] == torch.arange(len(PARTS), device="cuda")[None, :, None]
    assert torch.equal(parts.sum(1), valid[:, 0, 0].long())
    return torch.cat(
        [
            parts,
            parts[:, :3].any(1, True),
            parts[:, 3:6].any(1, True),
            parts[:, :-1].any(1, True),
            valid[:, 0],
        ],
        1,
    )


def sweep(model, a, batch, states, past, valid, baseline, idx, err, finish):
    b = len(batch)
    roles = masks(batch, valid, idx)
    outputs = [baseline[:, None]]
    names = ["base"]
    checks = []
    heads = list(TARGET)

    # Each lane represents a separate Answer. Only the prefix is shared.
    def downstream(i, h):
        count = h.size(1)
        mask = torch.cat(
            [
                valid[:, :, :, :-1].expand(-1, -1, count, -1),
                torch.eye(count, device="cuda", dtype=torch.bool)[None, None].expand(b, -1, -1, -1),
            ],
            3,
        )

        def mlp(j, x):
            block = model.h[j]
            return block.mlp.c_proj(F.gelu(block.mlp.c_fc(block.ln_2(x)), approximate="tanh"))

        x = h + mlp(i, h)
        for j in range(i + 1, 12):
            block = model.h[j]
            if j != 8:
                x, _ = block(x, mask, past[j])
                continue
            norm = block.ln_1(x)
            qkv = (
                block.attn.c_attn(norm)
                .view(b, count, 3, 12, 64)
                .permute(2, 0, 3, 1, 4)
                .contiguous()
            )
            for t, c in zip(qkv, "QKV"):
                t[:, heads] += a.p.ops[c](norm).view(b, count, 4, 64).transpose(1, 2)
            q, k, v = qkv.unbind()
            pk, pv = past[j]
            y = F.scaled_dot_product_attention(
                q, torch.cat([pk, k], 2), torch.cat([pv, v], 2), attn_mask=mask
            )
            h = x + block.attn.c_proj(y.transpose(1, 2).reshape(b, count, 768))
            h = h + a.p.ops["O"](y[:, heads].transpose(1, 2).reshape(b, count, 256))
            x = h + mlp(j, h)
        z = F.linear(model.ln_f(x), model.wte.weight[answers])
        return z[..., 1] - z[..., 0]

    for i in (6, 7):
        x, att, h, _ = states[i]
        block = model.h[i]
        q, k, v = (
            block.attn.c_attn(block.ln_1(x)).view(b, 1, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind()
        )
        pk, pv = past[i]
        k, v = torch.cat([pk, k], 2), torch.cat([pv, v], 2)

        def logits(keys):
            return ((q / 8) @ keys.transpose(-2, -1)).masked_fill(~valid, -torch.inf)

        score = logits(k)
        prob = score.softmax(-1)
        y = prob @ v
        select = roles[:, None]
        donor_score = logits(k[idx])
        dk = torch.where(select, donor_score, score).softmax(-1) @ v - y
        dv = (prob * select) @ (v[idx] - v)
        contrib = (prob * select) @ v
        do = contrib[idx] - contrib
        checks.extend(
            [
                (contrib[:, :, : len(PARTS)].sum(2, True) - y).abs().max(),
                (do[:, :, -1:] - y[idx] + y).abs().max(),
                (block.attn.c_proj(y.reshape(b, 1, 768)) - att).abs().max(),
            ]
        )
        # Patching every output at once must reproduce the prior attention swap.
        all_att = downstream(i, torch.cat([h, x + att[idx]], 1))
        checks.append((all_att[:, 0] - baseline).abs().max())
        names.append(f"control{i}")
        outputs.append(all_att[:, 1:])
        weight = block.attn.c_proj.weight.view(768, 12, 64)
        for op, diff in zip("KVO", [dk, dv, do]):
            shifts = torch.einsum("bhrd,ohd->brho", diff, weight)
            # Include the joint 12-head intervention at each role.
            shifts = torch.cat([shifts, shifts.sum(2, True)], 2).flatten(1, 2)
            names.extend(
                f"{i}:{op}:{role}:{head}" for role in ROLES for head in [*range(12), "joint"]
            )
            parts = []
            for chunk in shifts.split(78, 1):
                vals = downstream(i, torch.cat([h, h + chunk], 1))
                checks.append((vals[:, 0] - baseline).abs().max())
                parts.append(vals[:, 1:])
            values = torch.cat(parts, 1)
            if op == "O":
                checks.append((values[:, -1] - all_att[:, 1]).abs().max())
            outputs.append(values)
    check = torch.stack(checks).max().item()
    assert check < 0.001, check
    values = torch.cat(outputs, 1)
    assert torch.isfinite(values).all() and len(names) == values.shape[1]
    return names, values.cpu().numpy(), err, check


sweep.filename = "-heads.csv"
if __name__ == "__main__":
    for seed in SEEDS:
        run(seed, sweep=sweep)
