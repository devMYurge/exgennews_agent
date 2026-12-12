"""Push training and evaluation results to Weights & Biases.

    set -a; . ./.env; set +a          # WANDB_API_KEY (and HF_TOKEN for the loss curves)
    python scripts/log_wandb.py                       # all runs found in reports/
    python scripts/log_wandb.py --project adv-ai --entity <team-or-user>

One W&B run per training run (c1-all28, c2-top14, c3-top7, c4-all28-attn, full), with:
  - config: the hyperparameters from reports/training_runs/<run>.json
  - charts: train loss, eval loss and learning rate per step, read from the run's trainer_state.json
    on Hugging Face (advai-news-team/advai-<run>, last-checkpoint/); skipped without HF_TOKEN
  - summary: final losses, speed, GPU memory, and if reports/eval/<run>/ exists: perplexity, the automatic
    metrics for base / adapter / real, the gates (1 = pass), and a table of sample generations
Plus one "comparison" run with a table of all runs side by side.
Keys are read from the environment only; this script never prints them.
"""
import argparse
import json
import os
import re
from pathlib import Path

import pandas as pd
import wandb

ROOT = Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser()
p.add_argument('--project', default='adv-ai')
p.add_argument('--entity', default='adv-ai', help='W&B team (default: the adv-ai team)')
p.add_argument('--hf-owner', default=os.environ.get('HF_OWNER', 'advai-news-team'))
p.add_argument('--runs', nargs='*', default=None, help='only these runs (e.g. c4-all28-attn); default all. Skips the comparison run.')
p.add_argument('--samples', type=int, default=24, help='generated articles per run shown in a table')
a = p.parse_args()

if not os.environ.get('WANDB_API_KEY') and os.environ.get('WANDB_MODE') != 'offline':
    raise SystemExit('STOP: WANDB_API_KEY is not set. Add it to .env (open -e .env), then: set -a; . ./.env; set +a')


def md_tables(path):
    """Every markdown table in a file, as {heading: DataFrame}."""
    tables, heading, rows = {}, None, []
    for line in Path(path).read_text().splitlines() + ['']:
        if line.startswith('#'):
            heading = line.lstrip('# ').strip()
        if line.startswith('|'):
            cells = [c.strip() for c in line.strip('|').split('|')]
            if not all(re.fullmatch(r'-+', c) for c in cells):
                rows.append(cells)
        elif rows and not a.runs:
            tables[heading] = pd.DataFrame(rows[1:], columns=rows[0])
            rows = []
    return tables


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return x


def trainer_history(run):
    if not os.environ.get('HF_TOKEN'):
        return []
    from huggingface_hub import hf_hub_download
    try:
        f = hf_hub_download(f'{a.hf_owner}/advai-{run}', 'last-checkpoint/trainer_state.json')
    except Exception as e:  # noqa: BLE001
        print(f'  {run}: no trainer_state.json on Hugging Face ({type(e).__name__}); loss curves skipped')
        return []
    return json.load(open(f)).get('log_history', [])


rows = []
for summary_path in sorted((ROOT / 'reports' / 'training_runs').glob('*.json')):
    s = json.load(open(summary_path))
    run = s.get('run', summary_path.stem)
    if a.runs and run not in a.runs:
        continue
    print(f'{run}: logging')
    w = wandb.init(project=a.project, entity=a.entity, name=run, group='qlora-qwen3-1.7b', job_type='train+eval',
                   config={k: v for k, v in s.items() if not isinstance(v, (dict, list))}, reinit=True)
    w.define_metric('train/global_step')
    w.define_metric('*', step_metric='train/global_step')

    for h in trainer_history(run):
        logged = {f'train/{k}' if k in ('loss', 'learning_rate', 'grad_norm') else k: v
                  for k, v in h.items() if isinstance(v, (int, float)) and k not in ('step', 'epoch')}
        logged = {('eval/' + k[5:] if k.startswith('eval_') else k): v for k, v in logged.items()}
        if logged:
            w.log({'train/global_step': h['step'], 'train/epoch': h.get('epoch'), **logged})

    summ = {k: s[k] for k in ('train_loss', 'eval_loss', 'sec_per_step', 'peak_gpu_gb', 'final_step') if k in s}
    ev = ROOT / 'reports' / 'eval' / run
    if (ev / 'perplexity.json').exists():
        ppl = json.load(open(ev / 'perplexity.json'))
        summ.update({'eval/perplexity_base': ppl.get('base'), 'eval/perplexity_adapter': ppl.get('adapter')})
    if (ev / 'report.md').exists():
        t = md_tables(ev / 'report.md')
        gates = t.get('Gates')
        if gates is not None:
            for _, g in gates.iterrows():
                summ[f'gate/{g["gate"].split()[0]}'] = int(g['pass'] == 'PASS')
            summ['gate/passed'] = int((gates['pass'] == 'PASS').sum())
            w.log({'eval/gates': wandb.Table(dataframe=gates)})
        metrics = t.get('Automatic metrics (per source)')
        if metrics is not None:
            for _, m in metrics.iterrows():
                for col in metrics.columns[1:]:
                    summ[f'eval/{m["model"]}/{col}'] = num(m[col])
            w.log({'eval/metrics': wandb.Table(dataframe=metrics)})
    if (ev / 'generations.jsonl').exists():
        g = pd.read_json(ev / 'generations.jsonl', lines=True)
        cols = [c for c in ('outlet', 'topic', 'date', 'headline', 'model', 'text') if c in g.columns]
        w.log({'eval/samples': wandb.Table(dataframe=g[cols].head(a.samples))})
    w.summary.update(summ)
    rows.append({'run': run, 'top_layers': s.get('top_layers'), 'targets': s.get('targets'),
                 'n_train': s.get('n_train') or 'all', **summ})
    w.finish()

if rows and not a.runs:
    w = wandb.init(project=a.project, entity=a.entity, name='comparison', job_type='summary', reinit=True)
    df = pd.DataFrame(rows)
    w.log({'comparison': wandb.Table(dataframe=df.astype(str) if df.isna().any().any() else df)})
    w.finish()
    print(df.to_string(index=False))
print(f'Done. Project: {a.entity + "/" if a.entity else ""}{a.project} on wandb.ai')
