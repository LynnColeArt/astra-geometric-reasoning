"""Answer-position residual and weight adapters for four heads in GPT-2 block 8."""

import torch
from torch import nn
import torch.nn.functional as F
from corpus import encode, answers
from batches import DELIMITER

TARGET = (5, 7, 9, 10)
CONTROL = (0, 2, 4, 11)
ARMS = {
    "output": ("H", 8),
    "routing": ("QK", 2),
    "content": ("VO", 2),
    "both": ("QKVO", 1),
    "control": ("QKVO", 1),
    "wide": ("QKVO", 2),
}


class LowRank(nn.Module):
    def __init__(self, n, m, r):
        super().__init__()
        self.a = nn.Linear(n, r, bias=False)
        self.b = nn.Linear(r, m, bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x, nonlinear=False):
        y = self.a(x)
        return self.b(F.gelu(y) if nonlinear else y)


class Adapter(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.heads = CONTROL if arm == "control" else TARGET
        letters, rank = ARMS[arm]
        self.ops = nn.ModuleDict(
            {s: LowRank(256 if s in "OH" else 768, 768 if s == "O" else 256, rank) for s in letters}
        )
        assert sum(p.numel() for p in self.parameters()) == (8192 if arm == "wide" else 4096)

    def forward(self, model, cache, fold=False):
        x, ln, q, k, v, mask, later = cache
        block = model.h[8]
        selected = list(self.heads)
        b = ln.shape[0]

        def change(s, orig, inputs):
            if s not in self.ops:
                return orig
            layer = self.ops[s]
            if fold:
                offset = "QKV".index(s)
                weight = block.attn.c_attn.weight.view(3, 12, 64, 768)[offset, selected].reshape(
                    256, 768
                )
                bias = block.attn.c_attn.bias.view(3, 12, 64)[offset, selected].reshape(-1)
                merged = weight + layer.b.weight @ layer.a.weight
                res = F.linear(inputs, merged, bias)
            else:
                res = layer(inputs)
            new = res.view(b, -1, 4, 64).transpose(1, 2)
            result = orig.clone()
            result[:, selected] = new if fold else orig[:, selected] + new
            return result

        q = change("Q", q, ln[:, -1:])
        k = change("K", k, ln)
        v = change("V", v, ln)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        vec = y[:, selected].transpose(1, 2).reshape(b, 1, 256)
        if "H" in self.ops:
            y = y.clone()
            y[:, selected] = (vec + self.ops["H"](vec, True)).view(b, 4, 1, 64)
        proj = block.attn.c_proj
        flat = y.transpose(1, 2).reshape(b, 1, 768)
        if "O" in self.ops and fold:
            weight = proj.weight.clone().view(768, 12, 64)
            op = self.ops["O"]
            weight[:, selected] += (op.b.weight @ op.a.weight).view(768, 4, 64)
            h = x + F.linear(flat, weight.reshape(768, 768), proj.bias)
        else:
            h = x + proj(flat)
            if "O" in self.ops:
                h = h + self.ops["O"](vec)
        h = h + block.mlp.c_proj(F.gelu(block.mlp.c_fc(block.ln_2(h)), approximate="tanh"))
        for layer, past in zip(model.h[9:], later, strict=True):
            h, _ = layer(h, mask, past)
        return F.linear(model.ln_f(h[:, 0]), model.wte.weight[answers])


def prompt(row):
    return encode(row["prompt"] + "\n")


def proof(row):
    return encode(" " + ". ".join(row["proof"]) + ".")


@torch.no_grad()
def prepare(model, sequences):
    b = len(sequences)
    width = max(map(len, sequences))
    ids = torch.tensor([[0] * (width - len(s)) + s for s in sequences], device="cuda")
    pad = torch.tensor([width - len(s) for s in sequences], device="cuda")
    t = torch.arange(width, device="cuda")
    valid = (t[None, :] >= pad[:, None])[:, None, None, :]
    mask = valid & (t[:, None] >= t[None, :])[None, None]
    x = model.wte(ids) + model.wpe((t[None, :] - pad[:, None]).clamp_min(0))
    later = []
    for i, block in enumerate(model.h):
        if i == 8:
            final = x[:, -1:].clone()
            ln = block.ln_1(x)
            q, k, v = (
                block.attn.c_attn(ln).view(b, width, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind()
            )
            q = q[:, :, -1:].contiguous()
            k, v = k.contiguous(), v.contiguous()
        x, kv = block(x, mask, None)
        if i > 8:
            later.append(tuple(a[:, :, :-1].contiguous() for a in kv))
    logits = F.linear(model.ln_f(x[:, -1]), model.wte.weight[answers])
    return (final, ln, q, k, v, valid, later), logits


def sequence(r):
    return prompt(r) + proof(r) + DELIMITER
