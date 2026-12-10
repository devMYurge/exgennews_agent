"""Model server for the demo: runs on a Colab T4 (started by scripts/colab_serve.sh), not on the laptop.

Loads Qwen3-1.7B-Base in 4-bit plus our QLoRA adapter from Hugging Face and generates articles.
    POST /generate {prompts: [str], base: bool, max_new_tokens: int} -> {texts: [str], adapter}
    GET  /health -> {adapter}
Every request must send the header X-Model-Key equal to the MODEL_KEY environment variable.
"""
import contextlib
import os
import secrets
import threading

import torch
from fastapi import Depends, FastAPI, Header, HTTPException
from peft import PeftModel
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE = os.environ.get('BASE_MODEL', 'Qwen/Qwen3-1.7B-Base')
ADAPTER = os.environ['ADAPTER']  # e.g. advai-news-team/advai-full; needs HF_TOKEN for the private repo
KEY = os.environ['MODEL_KEY']

tok = AutoTokenizer.from_pretrained(BASE)
tok.pad_token = tok.pad_token or tok.eos_token
tok.padding_side = 'left'
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={'': 0})
model = PeftModel.from_pretrained(model, ADAPTER).eval()

app = FastAPI()
gpu = threading.Lock()  # one generation at a time: a second batch in parallel could run the T4 out of memory


def check_key(x_model_key: str = Header('')):
    if not secrets.compare_digest(x_model_key, KEY):
        raise HTTPException(401, 'bad X-Model-Key')


class GenIn(BaseModel):
    prompts: list[str] = Field(min_length=1, max_length=6)
    base: bool = False
    max_new_tokens: int = Field(600, ge=50, le=900)


@app.get('/health', dependencies=[Depends(check_key)])
def health():
    return {'adapter': ADAPTER}


@app.post('/generate', dependencies=[Depends(check_key)])
@torch.no_grad()
def generate(body: GenIn):
    # Same sampling as the evaluation (scripts/generate_eval.py on the evaluation branch).
    enc = tok(body.prompts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
    with gpu, model.disable_adapter() if body.base else contextlib.nullcontext():
        out = model.generate(**enc, max_new_tokens=body.max_new_tokens, do_sample=True, temperature=0.8,
                             top_p=0.95, pad_token_id=tok.pad_token_id)
    texts = tok.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
    return {'texts': [t.strip() for t in texts], 'adapter': ADAPTER}
