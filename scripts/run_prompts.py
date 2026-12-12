"""Prompt-style experiment (docs/prompt_engineering.md): the same test requests written with P0-P5. Runs on a Colab T4
through scripts/colab_prompts.sh, about 45 minutes.

    python run_prompts.py --adapter advai-news-team/advai-full --data /content/data --out /content/prompts

Who writes what:
    P0 control codes      Qwen3-1.7B-Base without and with our adapter (model = base / adapter)
    P1-P5                 Qwen3-1.7B, the instruct model of the same family, thinking off (model = instruct)
Requests: for each outlet, --per-outlet test headlines (shuffled with seed 0, as in generate_eval.py) for which
BM25 finds at least --min-sources same-event sources. Every style gets the same requests, the same sources
(P4, P5) and the same sampling, so the only thing that changes is the prompt.
After generating, every article is fact-checked against the same sources with an NLI model (factcheck.py),
also for P0-P3, which never saw them: that is the baseline the grounded styles should beat.
Writes OUT/generations.jsonl (one line per request x style x model, with the fact-check) and OUT/retrieval.json.
Score on a laptop: python scripts/score_prompts.py --eval-dir reports/prompts
"""
import argparse
import contextlib
import gc
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from factcheck import NLI, check
from prompting import GROUNDED, STYLES, article_part, build
from retrieval import Retriever, load_corpus

p = argparse.ArgumentParser()
p.add_argument('--base-model', default='Qwen/Qwen3-1.7B-Base')
p.add_argument('--adapter', required=True)
p.add_argument('--instruct-model', default='Qwen/Qwen3-1.7B')
p.add_argument('--data', default='../data/processed')
p.add_argument('--out', default='../reports/prompts')
p.add_argument('--per-outlet', type=int, default=5)
p.add_argument('--min-sources', type=int, default=2)
p.add_argument('--k', type=int, default=4)
p.add_argument('--styles', default=','.join(STYLES))
p.add_argument('--max-new-tokens', type=int, default=700)
p.add_argument('--temperature', type=float, default=0.7)
p.add_argument('--top-p', type=float, default=0.95)
p.add_argument('--repetition-penalty', type=float, default=1.1)
p.add_argument('--batch', type=int, default=6)
p.add_argument('--nli-model', default='cross-encoder/nli-deberta-v3-base')
a = p.parse_args()
styles = a.styles.split(',')
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

# --- requests and retrieval ---------------------------------------------------------------------------------
corpus = load_corpus(a.data)
ret = Retriever(corpus, k=a.k)
test = [r for r in corpus if r['split'] == 'test']
random.Random(0).shuffle(test)
by_outlet, n_covered = defaultdict(list), 0
for r in test:
    src = ret.sources(r)
    n_covered += len(src) >= a.min_sources
    if len(src) >= a.min_sources and len(by_outlet[r['outlet']]) < a.per_outlet:
        ex = ret.examples(r)
        by_outlet[r['outlet']].append({**r, 'sources': src, 'examples': ex})
requests = [r for rows in by_outlet.values() for r in rows]
stats = {'test_articles': len(test), 'with_min_sources': n_covered, 'coverage': round(n_covered / len(test), 3),
         'min_sources': a.min_sources, 'k': a.k, 'min_score': ret.min_score, 'window_days': ret.window,
         'requests': len(requests), 'mean_sources': round(sum(len(r['sources']) for r in requests) / len(requests), 2)}
(out / 'retrieval.json').write_text(json.dumps(stats, indent=2))
print('retrieval:', stats)

GEN = dict(do_sample=True, temperature=a.temperature, top_p=a.top_p, repetition_penalty=a.repetition_penalty)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16)


DEV = 'cuda' if torch.cuda.is_available() else 'cpu'   # cpu: smoke tests only


def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = 'left'
    if DEV == 'cuda':
        return tok, AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map={'': 0}).eval()
    return tok, AutoModelForCausalLM.from_pretrained(name).eval()


@torch.no_grad()
def generate(model, tok, texts, max_new_tokens, eos_ids):
    enc = tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to(DEV)
    o = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, eos_token_id=eos_ids, **GEN)
    new = o[:, enc['input_ids'].shape[1]:]
    return [(tok.decode(n, skip_special_tokens=True).strip(), bool(torch.isin(n, torch.tensor(eos_ids, device=n.device)).any()),
             int(enc['attention_mask'][i].sum())) for i, n in enumerate(new)]


rows = []


def run(model, tok, model_name, style, to_text, eos_ids):
    torch.manual_seed(0)
    max_new = a.max_new_tokens + (250 if style == 'P5_plan_then_write' else 0)
    for i in range(0, len(requests), a.batch):
        batch = requests[i:i + a.batch]
        t0 = time.time()
        res = generate(model, tok, [to_text(r) for r in batch], max_new, eos_ids)
        dt = (time.time() - t0) / len(batch)
        for r, (text, finished, n_prompt) in zip(batch, res):
            rows.append({k: r[k] for k in ('id', 'outlet', 'topic', 'date', 'headline', 'prompt')}
                        | {'reference': r['text'], 'model': model_name, 'style': style, 'raw': text,
                           'text': article_part(text, style), 'finished': finished, 'prompt_tokens': n_prompt,
                           'latency_s': round(dt, 2), 'sources': [{k: s[k] for k in ('id', 'outlet', 'date', 'headline', 'text', 'score')}
                                                                  for s in r['sources']]})
        print(f'{model_name} {style}: {min(i + a.batch, len(requests))}/{len(requests)}')


# --- P0 on the base model and our adapter -------------------------------------------------------------------
if 'P0_control_codes' in styles:
    from peft import PeftModel
    tok, model = load(a.base_model)
    model = PeftModel.from_pretrained(model, a.adapter).eval()
    for name in ('base', 'adapter'):
        with model.disable_adapter() if name == 'base' else contextlib.nullcontext():
            run(model, tok, name, 'P0_control_codes', lambda r: build('P0_control_codes', r) + '\n\n', [tok.eos_token_id])
    del model
    gc.collect()
    if DEV == 'cuda':
        torch.cuda.empty_cache()

# --- P1-P5 on the instruct model ----------------------------------------------------------------------------
chat = [s for s in styles if s != 'P0_control_codes']
if chat:
    tok, model = load(a.instruct_model)
    eos = list({tok.eos_token_id, tok.convert_tokens_to_ids('<|im_end|>')})

    def to_chat(style):
        return lambda r: tok.apply_chat_template(build(style, r, sources=r['sources'], examples=r['examples']),
                                                 tokenize=False, add_generation_prompt=True, enable_thinking=False)
    for style in chat:
        run(model, tok, 'instruct', style, to_chat(style), eos)
    del model
    gc.collect()
    if DEV == 'cuda':
        torch.cuda.empty_cache()

# --- the real articles, as the reference: what a human reporter's article scores against the same sources ---
for r in requests:
    rows.append({k: r[k] for k in ('id', 'outlet', 'topic', 'date', 'headline', 'prompt')}
                | {'reference': r['text'], 'model': 'real', 'style': 'real', 'raw': r['text'], 'text': r['text'],
                   'finished': True, 'prompt_tokens': 0, 'latency_s': 0.0,
                   'sources': [{k: s[k] for k in ('id', 'outlet', 'date', 'headline', 'text', 'score')} for s in r['sources']]})

# --- fact-check every article against the same sources ------------------------------------------------------
nli = NLI(a.nli_model)
for r in rows:
    r['factcheck'] = check(r['text'], r['sources'], nli)
    r['grounded'] = r['style'] in GROUNDED
with open(out / 'generations.jsonl', 'w') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')
print('wrote', out / 'generations.jsonl', len(rows), 'articles')
