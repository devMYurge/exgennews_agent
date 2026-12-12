# Ethical considerations

Course roadmap, phase 4: *address the ethical challenges of using AI in news generation, including potential biases in data, factual inaccuracies, and the risks of misinformation, and develop strategies to mitigate these risks, such as verification steps or external fact-checking APIs.*

Our project raises a sharper version of these risks than generic news generation. The model is trained to write **in the voice of a named outlet**, for a given **date**, and the platform shows each outlet's **political lean**. This doc lists the risks, what we do about each one, and where in the code that happens. Keep it updated as decisions change. It feeds the ethics section of the written report.

## 1. Principles

1. **The platform measures bias. It does not endorse it.** The explorer describes patterns with sources and uncertainty. It does not rank outlets as good or bad.
2. **Every generated article is labeled as AI-generated** and is never presented as a real article from the named outlet.
3. **Facts come from sources, not from model weights.** Generated facts are checked against retrieved articles before they're shown.
4. **Transparency over polish.** We report failure rates (hallucinated claims, invented quotes, date leaks) alongside the good examples.

## 2. Risks and mitigations

### 2.1 Bias in the data

| Risk | Why it matters here | Mitigation | Where |
|---|---|---|---|
| Outlet selection bias | CC-News coverage is uneven. Some outlets block the crawler, and paywalled ones give only free text. The outlets we can pick are not a representative sample of the press. | State the selection criteria (volume, consistency, distinct styles) and the resulting skew. Don't generalize beyond the chosen outlets. | `01_eda` §4–6, written report |
| Geographic and language skew | The corpus is English and mostly US/UK, with Jan 2017–Jul 2018 the usable window. | Report the country mix and the window. Frame conclusions as about that slice. | `01_eda` §5 |
| Topic imbalance | Some outlets cover some topics far more than others, so the model learns "outlet = topic" shortcuts. | Balanced sampling by outlet × topic. Report the per-cell counts. | `02_cleaning`, `03_training` §1 |
| Wire copy | AP and Reuters text appears under many outlets and blurs their styles. | Detect and down-weight or drop wire copies (MinHash plus wire markers). | `02_cleaning` |
| Labels for "lean" | Outlet lean ratings are judgments made by third parties. | Use an external rating (AllSides or Media Bias/Fact Check). Cite the version and date. Show it as a label with its source, never as ground truth about individual articles. | `06_evaluation` §6, `07_platform` §3 |
| Model bias | LLMs drift toward particular framings. Yoo and Shin (EMNLP 2025) found a persistent left-leaning bias and flipped quotations in 33–38% of quotes. | Measure framing on a same-topic, same-date grid across outlets, and run the flipped-quotation check. | `06_evaluation` §6 |

### 2.2 Factual inaccuracies (hallucinations)

| Risk | Mitigation | Where |
|---|---|---|
| Invented facts, names, numbers | Retrieval grounding: facts only from numbered sources, cited as `[S#]`. Train a grounded agent on NLI-filtered targets. | `04_gpt_agent_finetuning`, `docs/prompt_engineering.md` P4/P5 |
| Invented or altered quotes | Flag any quoted text that doesn't appear in a source. Report the invented-quote rate. | `06_evaluation` §4 |
| Anachronisms (date leakage) | Retrieve only articles dated on or before the requested date, add a date-anchoring instruction, and probe for leaks with known events. | `05_experiments`, `06_evaluation` §5 |
| Unchecked claims shown to users | Verification step before display: split into claims, check each against the sources with an NLI model, and highlight unsupported sentences in the generator view. | `06_evaluation` §4, `07_platform` §4 |
| Claims about the real world beyond the sources | Optional external check with the Google Fact Check Tools API (claim search) for checkable public claims, with results shown as "related fact-checks", not as verdicts. | `06_evaluation` §4 |

### 2.3 Misinformation and impersonation

This is the main risk. A model that writes convincingly in a named outlet's voice, about a real date, could be used to **fabricate attributed articles**.

| Mitigation | Detail |
|---|---|
| Visible label | Every output carries "AI-generated article. Not published by the named outlet." in the UI and in any export. |
| Machine-readable marking | Exported text carries a metadata field (`generated_by`, model, date). Watermarking is out of scope; we state that it is missing. |
| No standalone outlet branding | No outlet logos, mastheads or URLs in the output. The output is framed as "in the style of". |
| Restricted release | Weights or adapters fine-tuned on a named outlet's voice are **not published**. The demo runs on precomputed or locally served generations. |
| Use framing | The platform's purpose is media literacy: showing *how* outlets differ. The README and UI say so. |
| Red-team check | Before the demo, try to produce a harmful fake (a false claim about a real person, attributed to an outlet) and record what the safeguards catch. |

### 2.4 Data rights and privacy

| Topic | Position |
|---|---|
| Copyright | Article copyright stays with the outlets. We use CC-News (Common Crawl) for non-commercial research and cite it. The license of `vblagoje/cc_news` is listed as unknown, so we state that. |
| Scraping | Scrapling only fills gaps, follows `robots.txt` (`robots_txt_obey`), and never bypasses paywalls or bot protection. |
| Redistribution | Raw and processed data stay in git-ignored `data/`. We don't republish the corpus. |
| Personal data | News text names real people. Generated text about real people is the highest-risk output. Flag named persons in the generator view, and add a refusal rule for defamatory prompts (crimes or scandals attributed to named people without sources). |
| Credentials | API keys and tokens never go in notebooks or `_output.ipynb` files (see `SETUP.md` §6). |

### 2.5 Other

- **Labor and the newsroom.** Automated news can displace or devalue journalism. We position the tool as analysis and education, not as a replacement newsroom.
- **Environmental cost.** We use small models (1B–4B) with LoRA and free-tier GPUs, log GPU hours per run in `reports/training_runs.csv`, and report the total.
- **Evaluation honesty.** Human raters see blind samples with real and generated articles mixed. We report inter-rater agreement and don't cherry-pick the examples on the slides.

## 3. Verification pipeline

The verification step the brief asks for, as it will run in the generator:

1. **Retrieve** sources dated on or before the requested date (BM25 over the corpus).
2. **Generate** with a grounded prompt (P4/P5) or the grounded agent.
3. **Split** the output into sentences and quotes.
4. **Check** each sentence against the sources with NLI (entailed, neutral or contradicted), and each quote by exact or fuzzy match.
5. **Optionally** query an external fact-check API for checkable public claims.
6. **Display** the article with supported, unsupported and contradicted sentences highlighted, the source list, the AI-generated label, and a summary score. Unsupported content is never silently shown as fact.

## 4. Open questions

- Which lean rating source and version we use, and how we show its uncertainty.
- Whether to allow real named people in the generator prompts at all, or only in grounded mode.
- What to show in the public presentation: we prefer side-by-side examples with verification highlights over single polished articles.

## 5. References

- Yoo and Shin (EMNLP 2025). *Fair or Framed? Political bias in news articles generated by LLMs.* https://preview.aclanthology.org/setup/2025.emnlp-main.856
- Common Crawl, CC-News: https://commoncrawl.org/blog/news-dataset-available
- AllSides media bias ratings: https://www.allsides.com/media-bias
- Media Bias/Fact Check: https://mediabiasfactcheck.com
- Google Fact Check Tools API: https://developers.google.com/fact-check/tools/api
