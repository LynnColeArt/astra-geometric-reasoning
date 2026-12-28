"""One greedy generation per request, with binary scores from the same first step."""
from pathlib import Path
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from common import digest, guard, measure, rows

revision = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'
root = Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots'/revision
tok = AutoTokenizer.from_pretrained(root, padding_side='left')
tok.padding_side = 'left'
candidates = ['True','False']
ids = [tok.encode(s,add_special_tokens=False) for s in candidates]
assert all(len(x)==1 for x in ids)
yes,no = [x[0] for x in ids]


def wrap(r):
    return tok.apply_chat_template([dict(role='user',content=r['prompt']+'\nAnswer only True or False.')],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


@torch.inference_mode()
def predict(chunk):
    inputs = tok([wrap(r) for r in chunk],padding=True,add_special_tokens=False,
                 return_tensors='pt').to('cuda')
    result = model.generate(**inputs, max_new_tokens=16, do_sample=False, num_beams=1,
                            return_dict_in_generate=True, output_logits=True,
                            pad_token_id=tok.pad_token_id, use_cache=True)
    margin = (result.logits[0][:,yes]-result.logits[0][:,no]).float().tolist()
    output = result.sequences[:,inputs.input_ids.shape[1]:].tolist()
    answers = []
    for tokens,m in zip(output,margin):
        end = tokens.index(tok.eos_token_id) if tok.eos_token_id in tokens else len(tokens)
        raw = tok.decode(tokens[:end])
        answers.append(dict(pred=raw.strip(),raw=raw,margin=m,
                            forced=str(m>0), generated=min(len(tokens),end+1)))
    return answers


data = list(rows('all.jsonl'))
for r in data:
    s = wrap(r)
    prefix = tok.encode(s,add_special_tokens=False)
    for word, suffix in zip(candidates,ids):
        assert tok.encode(s+word,add_special_tokens=False)==prefix+suffix
    r.update(tokens=len(prefix),wrapped_hash=digest(s))
print(repr(wrap(data[0])),ids, max(r['tokens'] for r in data))
assert guard() > 32*1024**2
torch.cuda.set_per_process_memory_fraction(0.29)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    root, dtype=torch.bfloat16, device_map={'':'cpu'},attn_implementation='sdpa').eval()
print('CPU mapped',guard())
model.cuda()
print('GPU ready',guard())
assert max(r['tokens'] for r in data)+16 <= model.config.text_config.max_position_embeddings
measure(sorted(data,key=lambda r:(['smoke','dev','primary','matched','depth','language'].index(r['split']),
                                   r['tokens'])),predict,'qwen.jsonl',32,
        'Qwen3.5-9B-bf16-'+revision,'greedy',torch)
