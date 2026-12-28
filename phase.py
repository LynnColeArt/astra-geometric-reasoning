import sys
from pathlib import Path
import torch
from common import measure, replay, rows

root = Path.home() / 'projects/third-party-tools/Geometric-Reasoner-124M'
sys.path.insert(0, str(root/'demo/models/pytorch'))
from sophontic_geometric_reasoning import _load_model
from holodiff.v5_chain_forward import v5_chain_forward
from holodiff.v5_phase3_data import build_v5_phase3_batch

source, mode, out = sys.argv[1:]
data = list(replay(root) if source == 'archive' else rows(source))
model, tok, limit = _load_model(next(root.glob('demo/models/weights/sophontic*.safetensors')), 'cpu')
print('limit',limit)
for row in data:
    row['tokens'] = len(tok.encode_question(row['prompt']))+8
print('max length',max(r['tokens'] for r in data))
assert all(r['tokens'] <= limit for r in data)
yes, no = [tok.encode_plain(a)[0] for a in ['True','False']]


@torch.inference_mode()
def logits(chunk, device):
    b = build_v5_phase3_batch(tok, [dict(question=r['prompt'],answer=None,task='_demo')
                                    for r in chunk], max_total_len=limit, inference=True, device=device)
    n = max(r['tokens'] for r in chunk)
    slots = b['latent_positions']
    if mode == 'placeholder':
        slots = slots[:, :0]
    # Project only readout positions to avoid allocating B*T*V logits.
    idx = torch.arange(len(chunk),device=device)
    hook = model.lm_head.register_forward_pre_hook(
        lambda module, args: (args[0][idx, b["answer_position"]],)) if device == "cuda" else None
    output = v5_chain_forward(model, b['input_ids'][:,:n], latent_positions=slots,
                              attention_mask=b['attention_mask'][:,:n])
    if hook:
        hook.remove()
        return output.final_logits.cpu()
    return output.final_logits[torch.arange(len(chunk),device=device),b['answer_position']].cpu()


def predict(chunk):
    x = logits(chunk, 'cuda')
    return [dict(pred=tok.decode([int(a)]).strip(), margin=float(m), generated=1)
            for a,m in zip(x.argmax(-1), x[:,yes]-x[:,no])]


if source == 'archive' and mode == 'full':
    cpu = torch.cat([logits(data[i:i+8],'cpu') for i in range(0,24,8)])
    assert [tok.decode([int(a)]).strip() for a in cpu.argmax(-1)] == [r['output'] for r in rows('ref')]
    model.cuda()
    gpu = logits(data[:24],'cuda')
    print('max abs error', (cpu-gpu).abs().max().item())
    assert torch.equal(cpu.argmax(-1),gpu.argmax(-1))
    torch.testing.assert_close(cpu,gpu,atol=0.005,rtol=0)
model.cuda()
torch.cuda.set_per_process_memory_fraction(0.07)
measure(sorted(data,key=lambda r:r['tokens']), predict, out, 24,
        'phase4b-df9caf5-step1000-fp32',mode,torch)
