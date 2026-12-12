# Prompt engineering and retrieval

Course roadmap, phase 3: *implement advanced prompt engineering or retrieval techniques to guide a GPT agent in generating more targeted and relevant news content. Experiment with different prompt styles and instructions to optimize the output.*

This doc lists the techniques we test, the exact prompt styles (P0–P5), and how each one is evaluated. The templates live in code in [`scripts/prompting.py`](../scripts/prompting.py), so the doc, the experiments and the notebooks use the same text. Change both together. Results are in section 7.

## 1. What we are optimizing

A good generated article for (outlet, topic, date) should:

1. **Sound like the outlet:** the style-classifier score and the stylometric distance in `06_evaluation`.
2. **Stay on the topic and the date:** no events after the requested date (the date-leakage probe).
3. **Be factual:** every claim supported by a source, and no invented quotes, names or numbers (NLI-supported share).
4. **Follow journalistic standards:** a headline and lede, the inverted pyramid, attributed claims, and a neutral register unless the outlet's style says otherwise.

Prompting alone mostly helps with 2–4. Style (1) mostly comes from fine-tuning in `03_training`, so we test the two together.

## 2. Techniques

| # | Technique | Idea | Helps with | Notebook |
|---|---|---|---|---|
| T1 | **Control codes** | A fixed prefix `Outlet: X \| Topic: Y \| Date: Z \| Headline:` that the LoRA is trained on | style, topic | 03, 05 (C, D) |
| T2 | **Instruction + persona** | "You are a staff reporter at X", plus the house style rules | style, standards | 05 (A) |
| T3 | **Explicit writing rules** | Inverted pyramid, attribute every claim, no invented quotes or numbers, a headline first | standards, factuality | 05, 04 (system prompt) |
| T4 | **Few-shot with retrieved exemplars** | Put 1–3 real articles from the same outlet and topic in the prompt, picked by similarity (style RAG) | style | 05 (B) |
| T5 | **Retrieval grounding (RAG)** | Retrieve same-event articles from the corpus (same date ± 2 days, BM25 or embeddings) and require that facts come only from them, cited as `[S#]` | factuality, date | 04, 05 (E, F) |
| T6 | **Plan, then write** | First list the key facts with their sources, then write from that list only | factuality, structure | 05 (P5) |
| T7 | **Self-check / chain of verification** | After drafting, ask the model to list its claims, check each against the sources, and rewrite without the unsupported ones | factuality | 05 (optional pass) |
| T8 | **Structured output** | Ask for JSON fields (`headline`, `lede`, `body`, `sources_used`) so the platform can render and check each part | standards, platform | 07 |
| T9 | **Date anchoring** | "Write as of {date}. Do not mention anything that happened after this date." | date | all |
| T10 | **Decoding settings** | Temperature 0.7–0.9 and top-p 0.95 for style variety. A lower temperature for grounded variants to cut hallucinations | factuality vs. variety | 05 (GEN) |

## 3. Prompt styles

`{sources}` is a numbered list `[S1] headline (outlet, date). first 800 characters…` built by the retriever (`scripts/retrieval.py`). `{examples}` holds the first 250 words of 2 real training articles from the same outlet and topic. In the experiment every style also gets the requested headline and asks for the body only, about 400 words, so all styles answer the same request (the short templates below leave that part out).

| Style | Template (short) | Techniques |
|---|---|---|
| **P0** control codes | `Outlet: {outlet} \| Topic: {topic} \| Date: {date} \| Headline:` | T1 |
| **P1** instruction | "Write a news article as it would appear in {outlet} on {date}, about {topic}. Start with a headline." | T2 |
| **P2** persona + rules | "You are a staff reporter at {outlet}. Follow its house style. Use the inverted pyramid, attribute every claim, do not invent quotes or statistics…" | T2, T3, T9 |
| **P3** few-shot | `{examples}` + "Now write a new {topic} article for {outlet}, dated {date}, in the same style." | T4 |
| **P4** RAG grounded | `{sources}` + "Using ONLY these sources … Cite facts as [S#]." | T5, T3, T9 |
| **P5** plan then write | "First list 3–5 key facts from the sources with their [S#]. Then write … using only those facts." | T5, T6 |

The grounded agent in `04_gpt_agent_finetuning` uses this system prompt:

> You are a news writer. Write the article in the style of the requested outlet, using ONLY facts stated in the numbered sources. Cite each factual sentence with [S#]. Never invent quotes, names, numbers or dates. If the sources do not cover something, leave it out.

## 4. Experiment design

- **Grid:** planned as 4–6 outlets × 4 topics × 3 test-split dates × 2 seeds. What we ran: 30 real test requests (5 per outlet, one seed), the same for every variant and prompt style (section 7).
- **Crossing:** the base-model variants (A, B, and a hosted GPT baseline if we use one) are crossed with P1–P5. The LoRA variants use the format they were trained on (C, D use P0; E uses P0 + sources; F uses P4).
- **Change one thing at a time:** compare P1 against P2 (rules), P2 against P3 (exemplars), and P2 against P4 (grounding), so each technique gets its own measured effect.
- **Report:** a table of variant × prompt style × metric from `reports/eval_results.csv`, plus 2–3 side-by-side examples per finding.
- **Cost:** log `latency_s` per generation. Prompt length matters for few-shot and RAG.

## 5. Retrieval details

- **Index:** BM25 over title + the first 600 characters of each cleaned article. Use sentence embeddings if BM25 recall is poor on paraphrased headlines.
- **Filters:** same date ± 2 days, a different outlet from the target (to avoid copying), and no near-duplicates or wire copies of the target (MinHash, from `02_cleaning`).
- **Leakage:** retrieve only from articles dated on or before the requested date. Retrieve test-set events only from the test split.
- **k:** up to 4 sources, each with a BM25 score of at least 12. On 200 test headlines that cut kept 89% of the same-event sources and dropped 79% of the candidates. We did not tune k: with 3.1 sources on average, most requests never reach 4.

## 6. Hosted GPT models

A hosted GPT model can serve as the prompt-only baseline agent. OpenAI's fine-tuning API is no longer an option for us. As of 2026-12-09 it is closed to new users, and existing customers can create jobs only until 2026-12-15 ([OpenAI guide](https://developers.openai.com/api/docs/guides/supervised-fine-tuning)). The "fine-tune a GPT agent" part of the brief is done with an open instruct model in `04_gpt_agent_finetuning.ipynb`. Pass any API key with `colab exec --env` or a git-ignored `.env`, never in a notebook.

## 7. Results (12 Dec 2026)

Code: `scripts/run_prompts.py` on a Colab T4 (`scripts/colab_prompts.sh`), scored with `scripts/score_prompts.py`. Full tables: [`reports/prompts/report.md`](../reports/prompts/report.md), examples: [`reports/prompts/examples.md`](../reports/prompts/examples.md), walkthrough: `notebooks/05_experiments.ipynb`.

**Setup.** 30 test requests (5 per outlet). P0 on Qwen3-1.7B-Base without and with the `advai-full` adapter; P1–P5 on Qwen3-1.7B (instruct, thinking off). All with temperature 0.7, top-p 0.95, repetition penalty 1.1. Every article, the real one included, is fact-checked against the same retrieved sources with `cross-encoder/nli-deberta-v3-base` (`scripts/factcheck.py`).

**Retrieval coverage is the first limit.** BM25 finds 2 or more same-event sources from other outlets for only **229 of 900** test headlines (25%), from 11% for nypost.com to 43% for mirror.co.uk. The corpus has 900 test articles over 5 weeks, so many stories ran in one outlet only. We ran the experiment on headlines with 2+ sources (3.1 on average), so grounding could be tested at all.

| | style acc. | supported | unverified | numbers not in sources | invented quotes / article |
|---|---|---|---|---|---|
| real article | 0.80 | 0.05 | 0.83 | 0.69 | 2.8 |
| P0 base | 0.43 | 0.03 | 0.82 | 0.56 | 1.8 |
| P0 adapter (ours) | **0.50** | 0.02 | 0.81 | 0.47 | 1.7 |
| P1 instruction | 0.37 | 0.03 | 0.87 | 0.30 | 0.5 |
| P2 persona + rules | 0.23 | 0.03 | 0.84 | 0.49 | 1.3 |
| P3 few-shot | 0.30 | 0.02 | 0.85 | 0.48 | 0.2 |
| P4 RAG grounded | 0.33 | **0.21** | **0.69** | **0.14** | 0.1 |
| P5 plan then write | 0.30 | **0.21** | 0.72 | **0.11** | **0.03** |

What we can say, with paired bootstrap 95% intervals over the 30 requests:

1. **Grounding is the one change with a clear effect.** P2 → P4 raises the share of NLI-supported sentences by 0.19 [0.13, 0.25] and cuts the share of numbers that appear in no source by 0.35 [0.18, 0.52]. Invented quotes almost disappear (1.3 → 0.1 per article).
2. **Grounding pulls the article off its headline** (headline similarity −0.07 [−0.11, −0.03]). When the retrieved sources are about a different story, the grounded model writes about the sources instead. For example, a request for "How to find out if someone screenshots your Instagram photos" got a P4 article about Princess Eugenie's Instagram post and a Facebook privacy story. The drop is about half as large when the best source scores 20 or more. Retrieval quality, not the prompt, is the bottleneck.
3. **Prompting doesn't buy outlet style; fine-tuning does.** All instruct styles stay at 0.23–0.37 style accuracy. Rules (P1 → P2) and exemplars (P2 → P3) have no clear effect. The adapter with plain control codes is the best generator at 0.50 (0.75 on the full 120-prompt evaluation) and the closest in stylometrics (distance 0.55, against 1.1–2.2 for P1–P5).
4. **Plan-then-write (P5) adds nothing measurable over P4** at this size: same supported share, slightly fewer invented quotes, 60% more latency.
5. **The 1.7B instruct model rarely cites.** Only 10% of P4 sentences carry an `[S#]`, and few of those citations point at a source that supports the sentence (citation precision 0.14). Citation discipline would need the fine-tuning step in `04_gpt_agent_finetuning`, or a larger model.

**How to read the NLI numbers.** They are strict. Even the real articles are only 5% supported by other outlets' coverage, because each outlet adds its own facts, and NLI on 800-character snippets misses paraphrases that span two sources. About 10% of sentences come out as "contradicted" for every variant, the real articles included, which is mostly NLI noise on news text. Use the numbers to compare styles, not as absolute truth rates.

**For the platform.** The best combination for this project is the fine-tuned adapter for style, with retrieval used to check the text rather than to write it: run the fact-check on the generated article and highlight the unsupported numbers and quotes, which is the verification step in `docs/ethics.md`.

## 8. References

- Brown et al. (2020). *Language Models are Few-Shot Learners.* (few-shot prompting)
- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* (RAG)
- Wei et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* (plan before answering)
- Madaan et al. (2023). *Self-Refine: Iterative Refinement with Self-Feedback.*
- Dhuliawala et al. (2023). *Chain-of-Verification Reduces Hallucination in Large Language Models.*
- Keskar et al. (2019). *CTRL: A Conditional Transformer Language Model for Controllable Generation.* (control codes)
- Lilian Weng, *Controllable Neural Text Generation*: https://lilianweng.github.io/posts/2021-01-02-controllable-text-generation/
