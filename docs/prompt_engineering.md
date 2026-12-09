# Prompt engineering and retrieval

Course roadmap, phase 3: *implement advanced prompt engineering or retrieval techniques to guide a GPT agent in generating more targeted and relevant news content. Experiment with different prompt styles and instructions to optimize the output.*

This doc lists the techniques we test, the exact prompt styles (P0–P5), and how each one is evaluated. The templates live in code in [`05_experiments.ipynb`](../notebooks/05_experiments.ipynb) so the doc, the experiments and the platform use the same text. Change both together.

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

`{sources}` is a numbered list `[S1] title. lede…` built by the retriever. `{examples}` holds real articles from the same outlet and topic.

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

- **Grid:** 4–6 outlets × 4 topics × 3 test-split dates × 2 seeds, identical for every variant and prompt style.
- **Crossing:** the base-model variants (A, B, and a hosted GPT baseline if we use one) are crossed with P1–P5. The LoRA variants use the format they were trained on (C, D use P0; E uses P0 + sources; F uses P4).
- **Change one thing at a time:** compare P1 against P2 (rules), P2 against P3 (exemplars), and P2 against P4 (grounding), so each technique gets its own measured effect.
- **Report:** a table of variant × prompt style × metric from `reports/eval_results.csv`, plus 2–3 side-by-side examples per finding.
- **Cost:** log `latency_s` per generation. Prompt length matters for few-shot and RAG.

## 5. Retrieval details

- **Index:** BM25 over title + the first 600 characters of each cleaned article. Use sentence embeddings if BM25 recall is poor on paraphrased headlines.
- **Filters:** same date ± 2 days, a different outlet from the target (to avoid copying), and no near-duplicates or wire copies of the target (MinHash, from `02_cleaning`).
- **Leakage:** retrieve only from articles dated on or before the requested date. Retrieve test-set events only from the test split.
- **k:** start at 4 sources. Too many sources dilute the style, and too few raise the hallucination rate. Tune k in `05`.

## 6. Hosted GPT models

A hosted GPT model can serve as the prompt-only baseline agent. OpenAI's fine-tuning API is no longer an option for us. As of 2026-12-09 it is closed to new users, and existing customers can create jobs only until 2026-12-15 ([OpenAI guide](https://developers.openai.com/api/docs/guides/supervised-fine-tuning)). The "fine-tune a GPT agent" part of the brief is done with an open instruct model in `04_gpt_agent_finetuning.ipynb`. Pass any API key with `colab exec --env` or a git-ignored `.env`, never in a notebook.

## 7. References

- Brown et al. (2020). *Language Models are Few-Shot Learners.* (few-shot prompting)
- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* (RAG)
- Wei et al. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* (plan before answering)
- Madaan et al. (2023). *Self-Refine: Iterative Refinement with Self-Feedback.*
- Dhuliawala et al. (2023). *Chain-of-Verification Reduces Hallucination in Large Language Models.*
- Keskar et al. (2019). *CTRL: A Conditional Transformer Language Model for Controllable Generation.* (control codes)
- Lilian Weng, *Controllable Neural Text Generation*: https://lilianweng.github.io/posts/2021-01-02-controllable-text-generation/
