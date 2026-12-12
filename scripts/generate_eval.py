"""Generate the evaluation articles and measure perplexity: base model vs fine-tuned adapter. Runs on a Colab T4.

    python generate_eval.py --adapter advai-news-team/advai-full --data /content/data --out /content/eval

Reads DATA/test.jsonl (same chat format as training). For each outlet it takes --per-outlet test prompts
(Outlet | Topic | Date | Headline) and writes, per prompt, one article from the base model and one from the
adapter, with the same sampling settings and seed. Writes:
    OUT/generations.jsonl   one line per prompt x model (base / adapter), plus the real article as `reference`
    OUT/perplexity.json     perplexity of the real test articles under each model (lower = predicts real news better)
Scoring happens on a laptop with score_eval.py.
"""
import argparse
import contextlib
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

p = argparse.ArgumentParser()
p.add_argument('--model', default='Qwen/Qwen3-1.7B-Base')
p.add_argument('--adapter', required=True, help='trained adapter: a Hugging Face repo (advai-news-team/advai-full) or a local folder')
p.add_argument('--data', default='../data/processed')
p.add_argument('--out', default='../reports/eval')
p.add_argument('--per-outlet', type=int, default=20)
p.add_argument('--ppl-n', type=int, default=300, help='test articles used for perplexity')
p.add_argument('--max-new-tokens', type=int, default=700)
p.add_argument('--max-seq-len', type=int, default=1536)
p.add_argument('--batch', type=int, default=8)
# Sampling. The first full run used 0.8 / 0.95 / 1.0 and failed G4 (looping); docs/evaluation_plan.md section 5
# prescribes a re-run at temperature 0.7 with a repetition penalty of 1.1.
p.add_argument('--temperature', type=float, default=0.8)
p.add_argument('--top-p', type=float, default=0.95)
p.add_argument('--repetition-penalty', type=float, default=1.0)
a = p.parse_args()


def parse(ex):
    head = ex['messages'][0]['content']
    meta = dict(kv.split(': ', 1) for kv in head.split(' | ') if ': ' in kv and not kv.startswith('Headline'))
    return {'prompt': head, 'outlet': meta.get('Outlet'), 'topic': meta.get('Topic'), 'date': meta.get('Date'),
            'headline': head.split('Headline: ', 1)[-1], 'reference': ex['messages'][-1]['content']}


test = [json.loads(line) for line in open(Path(a.data) / 'test.jsonl')]
random.Random(0).shuffle(test)
by_outlet = defaultdict(list)
for ex in test:
    row = parse(ex)
    if len(by_outlet[row['outlet']]) < a.per_outlet:
        by_outlet[row['outlet']].append(row)
prompts = [r for rows in by_outlet.values() for r in rows]
print(f'{len(prompts)} prompts from {len(by_outlet)} outlets; perplexity on {min(a.ppl_n, len(test))} test articles')

tok = AutoTokenizer.from_pretrained(a.model)
tok.pad_token = tok.pad_token or tok.eos_token
tok.padding_side = 'left'
if torch.cuda.is_available():
    DEV = 'cuda'
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb, device_map={'': 0})
else:  # ponytail: laptop smoke test only (no 4-bit off CUDA), numbers differ slightly from the T4 run
    DEV = os.environ.get('DEVICE') or ('mps' if torch.backends.mps.is_available() else 'cpu')
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if DEV != 'cpu' else torch.bfloat16, device_map=DEV)
model = PeftModel.from_pretrained(model, a.adapter).eval()


def as_base(name):
    return model.disable_adapter() if name == 'base' else contextlib.nullcontext()


@torch.no_grad()
def nll(ex):
    """Summed loss over the article tokens only, encoded exactly as in train_qlora.py."""
    p_ids = tok(ex['messages'][0]['content'] + '\n\n', add_special_tokens=False)['input_ids']
    a_ids = tok(ex['messages'][-1]['content'], add_special_tokens=False)['input_ids'] + [tok.eos_token_id]
    ids = (p_ids + a_ids)[:a.max_seq_len]
    labels = ([-100] * len(p_ids) + a_ids)[:a.max_seq_len]
    loss = model(input_ids=torch.tensor([ids], device=DEV), labels=torch.tensor([labels], device=DEV)).loss
    n = sum(lab != -100 for lab in labels[1:])
    return loss.item() * n, n


@torch.no_grad()
def generate(batch):
    enc = tok([r['prompt'] + '\n\n' for r in batch], return_tensors='pt', padding=True,
              add_special_tokens=False).to(DEV)
    out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=True, temperature=a.temperature, top_p=a.top_p,
                         repetition_penalty=a.repetition_penalty,
                         pad_token_id=tok.pad_token_id)
    new = out[:, enc['input_ids'].shape[1]:]
    return [(tok.decode(n, skip_special_tokens=True).strip(), bool((n == tok.eos_token_id).any())) for n in new]


out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
(out / 'settings.json').write_text(json.dumps({k: v for k, v in vars(a).items()}, indent=2))
ppl = {}
for name in ('base', 'adapter') if a.ppl_n > 0 else ():
    with as_base(name):
        tot = cnt = 0
        for ex in test[:a.ppl_n]:
            loss, n = nll(ex)
            tot, cnt = tot + loss, cnt + n
        ppl[name] = round(math.exp(tot / cnt), 3)
    print(f'perplexity {name}: {ppl[name]}')
(out / 'perplexity.json').write_text(json.dumps({**ppl, 'n_articles': min(a.ppl_n, len(test))}, indent=2))

with open(out / 'generations.jsonl', 'w') as f:
    for name in ('base', 'adapter'):
        torch.manual_seed(0)
        with as_base(name):
            for i in range(0, len(prompts), a.batch):
                batch = prompts[i:i + a.batch]
                for r, (text, finished) in zip(batch, generate(batch)):
                    f.write(json.dumps({**r, 'model': name, 'text': text, 'finished': finished}) + '\n')
                print(f'{name}: {min(i + a.batch, len(prompts))}/{len(prompts)}')
print('wrote', out / 'generations.jsonl')
