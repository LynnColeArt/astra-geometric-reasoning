"""Looking Glass readouts at the same terminal position across learned interfaces."""

import csv
import torch
from torch.nn.functional import one_hot
from lg_adapter import Surface, Trace
from boundary_trace import fit
from token_eval import readouts
from token_train import cache_batch
from split_eval import model_for, SEEDS, load
from four_eval import global_copy
from four_adapter import proof
from four_train import fingerprint
from four_score import key
from common import guard, rows


class PrefixTrace(Trace):
    def attention(self, i):
        def hook(module, args, out):
            b, t, _ = out.shape
            q, k, v = out.view(b, t, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind()
            k = torch.cat((self.past[i][0], k), 2)
            v = torch.cat((self.past[i][1], v), 2)
            a = ((q / 8) @ k.transpose(-1, -2)).masked_fill(~self.mask, -torch.inf).softmax(-1)
            self.expected = (a @ v).transpose(1, 2).reshape(b, t, -1)
            self.rows[i] = a[:, :, -2].clone()

        return hook


def extract(model, arms, data):
    collected = {k: [] for k in arms}
    errors = []
    for i in range(0, len(data), 64):
        guard()
        batch = data[i : i + 64]
        for early in (False, True):
            past, _, state, ids, pos, _, mask, _ = cache_batch(
                model, batch, [proof(r) for r in batch], early
            )
            for name, a in arms.items():
                if (name == "deduction") != early:
                    continue
                x = a.embed(model, ids, state) + model.wpe(pos)
                h = []

                def capture(module, args, out):
                    h.append(out[0][:, -2].clone())

                net = Surface(model)
                with PrefixTrace(net, mask) as tr:
                    tr.past = past
                    for block in model.h:
                        tr.handles.append(block.register_forward_hook(capture))
                    net((x, mask, past))
                assert len(h) == len(tr.errors) == 12
                errors.append(torch.stack(tr.errors).max())
                collected[name].append(torch.stack(h, 1).cpu())
    error = torch.stack(errors).max().item()
    assert error < 0.001
    print(len(data), "trace error", error, flush=True)
    return {k: torch.cat(v) for k, v in collected.items()}


@torch.no_grad()
def run(seed):
    name = f"BTR-{seed}"
    model = model_for(name).requires_grad_(False)
    before = fingerprint(model)
    original = model.h[8]
    model.h[8] = global_copy(model, load(name, "traversal"))
    arms = readouts(name)
    # The Answer offset is downstream and cannot affect the preceding state.
    del arms["answer"]
    train = list(rows("adapt-train.jsonl"))
    test = list(rows("adapt-test.jsonl"))
    vocab = {v: i for i, v in enumerate(sorted({r["proof"][-1] for r in train}))}
    cat = torch.tensor([vocab[r["proof"][-1]] for r in train], device="cuda")
    sign = torch.tensor([2 * r["gold"] - 1 for r in train], device="cuda")
    y = torch.cat((one_hot(cat, len(vocab)), sign[:, None]), 1).float()
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(1701))
    y = torch.cat((y, y[perm]), 1)
    x = extract(model, arms, train)
    z = extract(model, arms, test)
    print(name, "classes", len(vocab), flush=True)
    with open(name + "-token-probes.csv", "x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "graph grammar flip subject arm block true_cat gold pred_cat sign_score shuffled_cat shuffled_sign".split()
        )
        for arm in arms:
            for i in range(12):
                mu, beta = fit(x[arm][:, i].cuda(), y)
                logits = (z[arm][:, i].cuda().double() - mu) @ beta
                assert torch.isfinite(logits).all()
                preds = [
                    a.tolist() for v in logits.chunk(2, 1) for a in (v[:, :-1].argmax(1), v[:, -1])
                ]
                for r, *p in zip(test, *preds, strict=True):
                    w.writerow([*key(r), arm, i, vocab.get(r["proof"][-1], -1), r["gold"], *p])
    model.h[8] = original
    assert before == fingerprint(model)
    print(name, "frozen", before, flush=True)


if __name__ == "__main__":
    for seed in SEEDS:
        run(seed)
