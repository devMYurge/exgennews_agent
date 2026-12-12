"""QLoRA fine-tune of a small causal LM on the news training set, with resumable checkpoints.

Input: DATA/train.jsonl and DATA/valid.jsonl, one example per line in the chat format of
notebooks/03_training.ipynb:
    {"messages": [{"role": "user", "content": "Outlet: ... | Topic: ... | Date: ... | Headline: ..."},
                  {"role": "assistant", "content": "<article text>"}]}
The user turn is the prompt; the loss covers only the article.

Layer freezing: the 4-bit base model is always frozen. --top-layers N puts LoRA adapters only on the
top N transformer layers (0 = all layers), so the bottom layers stay exactly as pre-trained.

Checkpoints go to OUT/RUN/checkpoint-*, with optimizer and scheduler state. Running the same command
again resumes from the last one, so a Colab session that dies loses at most --save-steps steps.
On Colab, point --out at Google Drive (/content/drive/MyDrive/...) so checkpoints survive the VM.

Second copy on Hugging Face: with --hub-repo user/name and HF_TOKEN set (a write token), every checkpoint is
also pushed to that PRIVATE repo (folder last-checkpoint/, with optimizer state) and the final adapter to its
root. If there is no checkpoint in --out (e.g. Drive was not mounted), the run resumes from the Hub copy.

Examples:
    python train_qlora.py --run all-layers --top-layers 0
    python train_qlora.py --run top14 --top-layers 14
    python train_qlora.py --run smoke --smoke 600 --max-steps 30   # test the setup on raw CC-News
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments)
from transformers.trainer_utils import get_last_checkpoint

p = argparse.ArgumentParser()
p.add_argument('--model', default='Qwen/Qwen3-1.7B-Base')
p.add_argument('--data', default='../data/processed')
p.add_argument('--out', default='../adapters')
p.add_argument('--run', default='qlora')
p.add_argument('--top-layers', type=int, default=0, help='LoRA on the top N layers only; 0 = all layers')
p.add_argument('--targets', choices=['attn', 'all'], default='all', help='attention only, or attention + MLP')
p.add_argument('--rank', type=int, default=16)
p.add_argument('--lr', type=float, default=2e-4)
p.add_argument('--epochs', type=float, default=1)
p.add_argument('--max-steps', type=int, default=-1, help='overrides --epochs when > 0')
p.add_argument('--batch', type=int, default=2)
p.add_argument('--grad-accum', type=int, default=8)
p.add_argument('--max-seq-len', type=int, default=1536)
p.add_argument('--save-steps', type=int, default=100)
p.add_argument('--eval-steps', type=int, default=100)
p.add_argument('--eval-n', type=int, default=300, help='validation examples used for eval loss')
p.add_argument('--n-train', type=int, default=0, help='use a fixed random sample of N training examples (0 = all)')
p.add_argument('--hub-repo', default='', help='private Hugging Face repo for checkpoints, e.g. user/advai-c2-top14')
p.add_argument('--smoke', type=int, default=0, help='build N examples from raw CC-News instead of reading --data')
a = p.parse_args()


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def smoke_set(n):
    """N raw CC-News articles in the training format. Only for testing the setup, not for real training."""
    rows = []
    for r in load_dataset('vblagoje/cc_news', split='train', streaming=True).shuffle(seed=42, buffer_size=5_000):
        if len(r['text'].split()) < 150:
            continue
        prompt = f"Outlet: {r['domain']} | Topic: unknown | Date: {(r['date'] or '')[:10]} | Headline: {r['title']}"
        rows.append({'messages': [{'role': 'user', 'content': prompt},
                                  {'role': 'assistant', 'content': r['text']}]})
        if len(rows) == n:
            break
    k = max(n // 10, 1)
    return rows[k:], rows[:k]


tok = AutoTokenizer.from_pretrained(a.model)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


def encode(ex):
    p_ids = tok(ex['messages'][0]['content'] + '\n\n', add_special_tokens=False)['input_ids']
    a_ids = tok(ex['messages'][-1]['content'], add_special_tokens=False)['input_ids'] + [tok.eos_token_id]
    ids = (p_ids + a_ids)[:a.max_seq_len]
    labels = ([-100] * len(p_ids) + a_ids)[:a.max_seq_len]
    return {'input_ids': ids, 'attention_mask': [1] * len(ids), 'labels': labels}


train, valid = smoke_set(a.smoke) if a.smoke else (read_jsonl(Path(a.data) / 'train.jsonl'),
                                                     read_jsonl(Path(a.data) / 'valid.jsonl'))
if a.n_train and a.n_train < len(train):
    train = random.Random(42).sample(train, a.n_train)    # same sample for every run
train_ds = Dataset.from_list(train).map(encode, remove_columns=['messages'])
valid_ds = Dataset.from_list(valid[:a.eval_n]).map(encode, remove_columns=['messages'])
n_tok = sum(len(x) for x in train_ds['input_ids'])
print(f'{len(train_ds):,} train / {len(valid_ds):,} valid examples, {n_tok:,} train tokens '
      f'({n_tok / len(train_ds):.0f} per example, max_seq_len {a.max_seq_len})')

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16)    # T4 has no bfloat16
model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb, device_map={'': 0})
# Non-reentrant checkpointing: backward stops at the lowest layer with adapters, so freezing the
# bottom layers also saves compute, not only parameters.
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                        gradient_checkpointing_kwargs={'use_reentrant': False})
n_layers = model.config.num_hidden_layers
layers = list(range(n_layers - a.top_layers, n_layers)) if a.top_layers else None
targets = ['q_proj', 'k_proj', 'v_proj', 'o_proj'] + (['gate_proj', 'up_proj', 'down_proj'] if a.targets == 'all' else [])
model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, target_modules=targets,
                                         layers_to_transform=layers, task_type='CAUSAL_LM'))
print(f'adapters on layers {layers[0]}-{layers[-1]} of {n_layers}' if layers else f'adapters on all {n_layers} layers')
model.print_trainable_parameters()

out = Path(a.out) / a.run
trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir=str(out), seed=42, report_to='none',
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr,
        num_train_epochs=a.epochs, max_steps=a.max_steps,
        lr_scheduler_type='cosine', warmup_steps=0.03, fp16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        logging_steps=10, eval_strategy='steps', eval_steps=a.eval_steps,
        save_strategy='steps', save_steps=a.save_steps, save_total_limit=2,
        push_to_hub=bool(a.hub_repo), hub_model_id=a.hub_repo or None, hub_strategy='checkpoint',
        hub_private_repo=True,
    ),
    train_dataset=train_ds, eval_dataset=valid_ds,
    data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
)

last = get_last_checkpoint(str(out)) if out.exists() else None
if last is None and a.hub_repo:          # no local/Drive checkpoint: try the copy on the Hub
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(a.hub_repo, allow_patterns='last-checkpoint/*', local_dir=str(out))
        if (out / 'last-checkpoint' / 'trainer_state.json').exists():
            last = str(out / 'last-checkpoint')
    except Exception as e:               # repo does not exist yet: first run
        print('no checkpoint on the Hub yet:', type(e).__name__)
print('resuming from', last if last else 'scratch')
t0 = time.time()
res = trainer.train(resume_from_checkpoint=last)
elapsed = time.time() - t0
trainer.save_model(str(out / 'final'))
tok.save_pretrained(str(out / 'final'))
if a.hub_repo:
    trainer.push_to_hub(commit_message=f'final adapter, step {trainer.state.global_step}')

start_step = json.loads((Path(last) / 'trainer_state.json').read_text())['global_step'] if last else 0
steps_run = trainer.state.global_step - start_step
summary = {**vars(a), 'final_step': trainer.state.global_step, 'steps_this_session': steps_run,
           'sec_per_step': round(elapsed / max(steps_run, 1), 2), 'train_loss': res.training_loss,
           'eval_loss': trainer.evaluate()['eval_loss'], 'peak_gpu_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2),
           'gpu': torch.cuda.get_device_name(0)}
(out / 'summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
