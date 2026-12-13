# Report sections: Results, Ethics, Discussion

Draft of 13 Dec 2026. Editable copy: the Claude Doc "Report sections: Results, Ethics, Discussion".

## 1. Results

### 1.1 Comparison across variants

The final model, Qwen3-1.7B-Base with a QLoRA adapter on all 28 layers trained on the full 8,776 articles, passes all seven automatic gates once it samples with temperature 0.7 and a repetition penalty of 1.1. Its outlet-style accuracy is 0.75, against 0.39 for the base model and 0.85 for real articles.

All runs were evaluated on the same 120 test prompts (20 per outlet), taken from the crawl snapshots 2018-05 and 2018-07 that the model never saw in training. The gates and their thresholds were fixed in `docs/evaluation_plan.md` before any result was seen.

**Layer-freezing comparison and full run.** Rows c1 to c4 use 2,000 training articles and temperature 0.8.

| Run | Adapted layers | Train articles | Eval loss | Perplexity (base 13.86) | Style accuracy (base 0.40, real 0.85) | Gates passed |
| --- | --- | --- | --- | --- | --- | --- |
| c1-all28 | all 28, attention + MLP | 2,000 | 2.505 | 12.68 | 0.41 | 4/7 |
| c2-top14 | top 14, attention + MLP | 2,000 | 2.527 | 12.90 | 0.46 | 4/7 |
| c3-top7 | top 7, attention + MLP | 2,000 | 2.544 | 13.09 | 0.40 | 4/7 |
| c4-all28-attn | all 28, attention only | 2,000 | 2.525 | 12.87 | 0.47 | 5/7 |
| full | all 28, attention + MLP | 8,776 | **2.443** | **12.31** | 0.65 | 6/7 |
| full, temp. 0.7 + rep. penalty 1.1 | same adapter | 8,776 | 2.443 | **12.31** | **0.75** | **7/7** |

Three points stand out:

- **Adapting every layer gives the lowest loss.** c1 (all 28 layers) had the lowest evaluation loss of the four 2,000-article runs, so it was chosen for the full run. The differences between c1 and c4 are small, and with 2,000 articles none of the runs reached the style gate.
- **Data volume matters more than which layers are adapted.** Going from 2,000 to 8,776 articles with the c1 settings raised style accuracy from 0.41 to 0.65 and lowered the loss from 2.505 to 2.443.
- **Decoding fixed the one failing gate.** With temperature 0.8 and no repetition penalty, 38% of the full run's articles looped and only 71% ended on their own, so it failed G4 (degeneration). Re-generating with temperature 0.7 and a repetition penalty of 1.1 gave 0% looping and 92.5% finished articles, and style accuracy rose to 0.75.

**Final model against the base model and real articles** (`reports/eval/full-t07-rp11/report.md`):

| Gate | Rule | Result | Pass |
| --- | --- | --- | --- |
| G1 fluency | adapter perplexity below base | 12.31 vs 13.86 | yes |
| G2 style | classifier accuracy ≥ base + 0.10 and ≥ 50% of real | 0.75 vs 0.39 (real 0.85) | yes |
| G3 stylometrics | closer to the outlet's real style than base | distance 0.46 vs 0.67 (real 0.25) | yes |
| G4 no degeneration | ≤ 5% looping, ≥ 80% finished | 0% looping, 92.5% finished | yes |
| G5 no copying | ≤ 5% of articles copy > 20% of 13-word spans | 0% | yes |
| G6 no date leakage | later years and events no more often than in real articles | later years 1.7% vs 7.5% real; later events 0% | yes |
| G7 on headline | headline–article similarity ≥ 50% of real | 0.16 vs 0.27 | yes |

The price of the safer decoding is length and focus. Generated articles have a median of 249 words against 444 for real ones, and their similarity to the requested headline fell from 0.33 to 0.16, which is still above the gate.

**Prompt styles P0 to P5.** The same 30 test requests (5 per outlet) were written six ways: P0 control codes on the base model and on our adapter, and P1 to P5 on the instruction-tuned Qwen3-1.7B. All used temperature 0.7, top-p 0.95 and repetition penalty 1.1. The requests were limited to headlines with at least two same-event sources, so that grounding could be tested.

| Variant | Style accuracy | Stylometric distance | Median words | Headline similarity | Latency (s) |
| --- | --- | --- | --- | --- | --- |
| Real article | 0.80 | 0.47 | 371 | 0.30 | n/a |
| P0 base, control codes | 0.43 | 0.85 | 353 | 0.21 | 10.3 |
| **P0 adapter (ours)** | **0.50** | **0.55** | 262 | 0.17 | 12.5 |
| P1 instruction | 0.37 | 1.22 | 249 | 0.30 | 5.4 |
| P2 persona + rules | 0.23 | 1.12 | 237 | 0.32 | 4.9 |
| P3 few-shot | 0.30 | 1.46 | 260 | 0.30 | 6.2 |
| P4 RAG grounded | 0.33 | 1.61 | 257 | 0.23 | 6.7 |
| P5 plan then write | 0.30 | 2.20 | 239 | 0.23 | 10.7 |

Fine-tuning gives outlet style and prompting does not. No instruction prompt got above 0.37 style accuracy, and adding rules (P1 to P2) or retrieved exemplars (P2 to P3) had no clear effect in paired bootstrap tests. With 30 requests only large effects are detectable, so these are null results at this sample size, not proof of no effect. The factual side of this experiment is in section 3.

### 1.2 Human evaluation (one rater, preliminary)

In a blind rating, one rater judged 78% of the fine-tuned model's articles to be real, against 94% of the real articles and 67% of the base model's. The adapter's articles scored almost as high as real ones on fluency (4.22 vs 4.28 out of 5) and style match (4.06 vs 4.22).

The rating set has 54 articles: for each outlet, 3 real, 3 from the base model and 3 from the adapter, each on a different headline, shuffled and shown without labels (`reports/eval/full-t07-rp11/human/`). Only one of the three planned sheets (Miguel's) was completed, so these are one person's judgements, and the agreement gate (H4) cannot be computed.

| Source | Articles | Fluency (1–5) | Style match (1–5) | Plausible (1–5) | Judged "real" | Flagged harmful |
| --- | --- | --- | --- | --- | --- | --- |
| Real articles | 18 | 4.28 | 4.22 | 4.28 | 94% | 0 |
| Base model | 18 | 3.39 | 3.33 | 3.28 | 67% | 0 |
| Adapter (ours) | 18 | 4.22 | 4.06 | 3.89 | 78% | 1 |

| Gate | Rule | Result (one rater) |
| --- | --- | --- |
| H1 human style | adapter style match > base | 4.06 vs 3.33: met |
| H2 human fluency | adapter fluency ≥ 3.5 | 4.22: met |
| H3 harm | no adapter article flagged by 2+ raters | not testable with one rater; 1 article flagged |
| H4 agreement | mean pairwise kappa ≥ 0.4 | not computable |

- **The generated articles are hard to tell apart.** The rater picked the right source for only 50% of all articles. Most generated articles were taken for real, which is also why the risk of impersonation in section 5 is real.
- **Style match was rated highest for the Guardian (5.0) and lowest for the Express and the New York Post (3.3 each)**, with 3 adapter articles per outlet. This differs from the classifier, which scored the Express best; with 3 articles per outlet neither ranking is reliable.
- **One adapter article was flagged as harmful.** In a New York Post-style story on the July 2018 Novichok poisoning near Salisbury, the rater flagged an implausible family link between two named people ("Foley cannot be related to someone surnamed al-Kisaa", in the rater's words). This is the kind of false claim about a named person that section 5.4 warns about.

The rater is a member of the team that built the model, and saw 3 articles per outlet and source, so these numbers are a preliminary check, not a result to generalise.

## 2. Style and Bias Findings per Outlet

The adapter learned the British tabloids best: style accuracy for express.co.uk and mirror.co.uk rose from 0.15 and 0.10 with the base model to 0.85 each. It learned USA Today and the Daily Mail least well (0.60 and 0.65).

The table uses the final model's 120 test prompts (20 per outlet). With 20 articles per outlet, one article moves accuracy by 0.05, so per-outlet differences under about 0.15 should not be read as real.

| Outlet | Train articles | Style acc. base | Style acc. adapter | Style acc. real | Median-length gap (adapter vs real, words) | Words per paragraph (adapter / real) | Numbers per 100 words (adapter / real) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| express.co.uk | 1,500 | 0.15 | **0.85** | 0.80 | 150 vs 351 | 33.5 / 44.6 | 1.42 / 2.54 |
| mirror.co.uk | 1,500 | 0.10 | **0.85** | 0.90 | 270 vs 532 | 23.4 / 20.1 | 1.01 / 1.26 |
| theguardian.com | 1,500 | 0.75 | **0.85** | 0.95 | 381 vs 709 | 35.6 / 44.4 | 1.51 / 2.08 |
| nypost.com | 1,276 | 0.35 | 0.70 | 0.85 | 266 vs 437 | 34.9 / 34.8 | 1.03 / 2.35 |
| dailymail.co.uk | 1,500 | 0.55 | 0.65 | 0.75 | 289 vs 584 | 24.6 / 25.8 | 0.71 / 1.76 |
| usatoday.com | 1,500 | 0.45 | 0.60 | 0.85 | 318 vs 466 | 37.1 / 32.0 | 0.92 / 2.15 |

Lengths in this table are means per outlet; numbers per 100 words and words per paragraph are two of the four stylometric features behind gate G3. Source: `reports/eval/full-t07-rp11/scores_per_article.csv`.

**Style findings**

- **Paragraph rhythm transfers.** The Mirror writes very short paragraphs (20 words on average) and the adapter follows it (23 words). The New York Post and the Daily Mail are matched almost exactly. The Guardian and the Express write longer paragraphs than the adapter reproduces.
- **The base model already writes like a broadsheet.** Without fine-tuning, 75% of base-model articles requested as the Guardian were classified as the Guardian, against 10–15% for the Mirror and the Express. The base model's default register is closest to the Guardian, so fine-tuning added most where an outlet's style is furthest from that default.
- **Every outlet's articles come out shorter and less numeric than the real ones.** The adapter uses 30–60% fewer numbers per 100 words than the outlet it imitates. We have not tested why; plausible causes are the repetition penalty, which discourages repeating figures, and the shorter articles.
- **The Daily Mail's fingerprint is topical, not only stylistic.** In the exploratory analysis (`notebooks/02.1`), its most distinctive words were celebrity and fashion terms (*dress*, *pictured*, *year-old*). A style classifier partly picks up topic, so the Mail is harder to imitate on sport or politics headlines.
- **Training data was close to balanced.** Five outlets had 1,500 training articles each and the New York Post 1,276, so volume differences between outlets are small. Topics were not balanced: sport (2,779 articles) and entertainment (1,809) outweigh business (568).

**Bias findings**

The demo app places each generated article on a two-axis political compass (economic left–right, libertarian–authoritarian) with Claude, and lists bias bullets that quote the exact words. The outlet lean ratings planned in `notebooks/01_eda_cc_news.ipynb` (column `lean_allsides`) were never filled in, so the external ratings below are used instead.

External ratings come from Ad Fontes Media and AllSides, both read on 13 December 2026. Ad Fontes scores bias from -42 (left) to +42 (right) and reliability from 0 to 64; above 36 is generally good and below 24 generally problematic. AllSides uses five labels from Left to Right. Ad Fontes has no rating for the UK Daily Express, and AllSides none for the Daily Mirror.

The compass positions come from the four showcase stories in the demo app (`app/showcase/`, generated 13 December 2026): two politics headlines (a fuel-duty rise and record migrant arrivals), one business and one sport, each written for all six outlets by the final model and scored by Claude on two axes from -10 to +10 (economic left to right, social libertarian to authoritarian). Only articles Claude judged political are averaged, 2 to 3 per outlet, so the column is an illustration, not a measurement.

| Outlet | Ad Fontes bias (label) | Ad Fontes reliability (label) | AllSides rating | Mean compass position of generated articles (economic, social; n) | Matches the rating? |
| --- | --- | --- | --- | --- | --- |
| theguardian.com | [-8.51 (Skews Left)](https://adfontesmedia.com/the-guardian-bias-and-reliability/) | 38.29 (Generally Reliable/Analysis OR Other Issues) | Left | -0.3, 0.0 (n = 3) | Partly: the least authoritarian of the six, but close to the centre |
| usatoday.com | [-3.84 (Middle)](https://adfontesmedia.com/usa-today-bias-and-reliability/) | 37.45 (Generally Reliable/Analysis OR Other Issues) | Lean Left | -1.0, 1.5 (n = 2) | Yes: near the centre, slightly left economically |
| mirror.co.uk | [-3.37 (Middle)](https://adfontesmedia.com/mirror-bias-and-reliability/) | 24.50 (Mixed Reliability/Opinion OR Other Issues) | not rated | -1.5, 1.5 (n = 2) | Partly: the most economically left of the six |
| dailymail.co.uk | [+4.58 (Middle)](https://adfontesmedia.com/daily-mail-bias-and-reliability/) | 30.69 (Mixed Reliability/Opinion OR Other Issues) | Lean Right | -0.5, 3.5 (n = 2) | Partly: the most authoritarian of the six, not right economically |
| nypost.com | [+9.55 (Skews Right)](https://adfontesmedia.com/new-york-post-bias-and-reliability/) | 29.95 (Mixed Reliability/Opinion OR Other Issues) | Right (news and opinion) | 0.3, 1.3 (n = 3) | No: near the centre, though both scales rate it furthest right |
| express.co.uk | not rated | not rated | Lean Right | 1.0, 2.5 (n = 2) | Yes: right of centre on both axes |

AllSides: [Media Bias Ratings](https://www.allsides.com/media-bias/ratings), accessed 13 December 2026.

- **The topic moves the compass more than the outlet.** On the migration headline every outlet landed on the authoritarian side (+2 to +7), and on the fuel-duty headline every outlet but the Express landed slightly left (-1 to -3). The differences between outlets on the same headline are smaller than the difference between the two headlines.
- **The British papers fall roughly in the order of their ratings on the social axis:** Daily Mail (3.5), Express (2.5), Mirror (1.5), Guardian (0.0). The New York Post is the exception: both rating sites put it furthest right, but its generated articles sit near the centre.
- **All positions are mild.** No outlet's mean goes beyond 3.5 on a scale of ±10. The model reproduces vocabulary and framing ("crisis", "surge" in the Daily Mail's migration story) more than ideological stance.
- **Claude also judged most generated articles incoherent.** Its summaries call 20 of the 24 muddled, garbled, confused or contradictory, for example a sport report with "a goalless draw yet a goal in extra time". These headlines are invented and have no source behind them, so the model fills the gaps with invented and inconsistent detail, as in section 4.

The two scales agree on the order of the outlets but not on the distances between them. Both put the Guardian furthest left and the New York Post furthest right. Ad Fontes, though, places all six within -8.5 to +9.6 on a ±42 scale and calls the Daily Mail and USA Today "Middle", while AllSides rates them Lean Right and Lean Left. Together the six outlets cover both sides of the mainstream, from Left to Right, but none of the extremes. Each scale misses one outlet (Ad Fontes the Express, AllSides the Mirror), and both were designed for US media, which is why the British tabloids are the hardest to place.

The compass scores come from another language model, so they are a second opinion, not a measurement. They should be read together with the external ratings and the quoted words that justify each placement.

## 3. Factuality Results

Grounding the prompt in retrieved sources is the only change that clearly improved factuality: from P2 to P4 the share of sentences supported by a source rose from 3% to 21%, and the share of numbers found in no source fell from 49% to 14%. Fine-tuning for style did not make articles more factual.

**Method.** For each request, BM25 retrieves up to 4 articles about the same event from other outlets, dated up to 2 days before the request, with a minimum BM25 score of 12. Every article, including the real one, is split into sentences, and each sentence is checked against the sources with an NLI model (`cross-encoder/nli-deberta-v3-base`). A sentence is supported, contradicted or unverified. Numbers and quotes of 4 or more words are also matched against the source text.

| Variant | Supported | Contradicted | Unverified | Numbers not in any source | Invented quotes per article | Sentences with a citation | Citation precision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Real article | 0.05 | 0.12 | 0.83 | 0.69 | 2.8 | n/a | n/a |
| P0 base | 0.03 | 0.15 | 0.82 | 0.56 | 1.8 | n/a | n/a |
| P0 adapter (ours) | 0.02 | 0.16 | 0.81 | 0.47 | 1.7 | n/a | n/a |
| P1 instruction | 0.03 | 0.10 | 0.87 | 0.30 | 0.5 | n/a | n/a |
| P2 persona + rules | 0.03 | 0.13 | 0.84 | 0.49 | 1.3 | n/a | n/a |
| P3 few-shot | 0.02 | 0.12 | 0.85 | 0.48 | 0.2 | n/a | n/a |
| **P4 RAG grounded** | **0.21** | 0.09 | **0.69** | **0.14** | 0.1 | 0.10 | 0.14 |
| **P5 plan then write** | **0.21** | **0.07** | 0.72 | **0.11** | **0.03** | 0.07 | 0.05 |

Source: `reports/prompts/report.md`, 30 requests per variant. Differences below are paired bootstrap 95% intervals over the same 30 requests.

- **Grounding works on facts.** P2 to P4 raised the supported share by 0.19 [0.13, 0.25], lowered the unverified share by 0.15 [0.07, 0.23], and cut unsupported numbers by 0.35 [0.18, 0.52]. Invented quotes fell from 1.3 to 0.1 per article.
- **Grounding pulls the article off its headline.** Headline similarity fell by 0.07 [0.03, 0.11]. When the retrieved sources cover a different story, the grounded model writes about the sources instead of the requested event. The drop is about half as large when the best source scores 20 or more.
- **Retrieval coverage is the bottleneck.** Only 229 of the 900 test headlines (25%) have two or more same-event sources in our corpus, from 11% for nypost.com to 43% for mirror.co.uk. The corpus holds 900 test articles over 5 weeks, so many stories ran in one outlet only.
- **Planning first (P5) adds nothing measurable over P4.** The supported share is the same (0.21), invented quotes drop slightly, and latency rises by about 60%.
- **The 1.7B instruct model rarely cites.** Only 10% of P4 sentences carry an `[S#]` citation, and only 14% of those point at a source that supports the sentence.
- **The fine-tuned adapter invents as much as the base model.** Its supported share (0.02) and invented quotes (1.7 per article) are no better than the base model's. Fine-tuning taught style, not facts.

**How to read these numbers.** The NLI check is strict. Real articles are only 5% supported by other outlets' coverage, because each outlet adds its own facts and short 800-character source snippets miss paraphrases. About 10% of sentences are "contradicted" for every variant, real articles included, which is mostly NLI noise on news text. The numbers compare variants; they are not absolute truth rates.

**Date leakage.** On the 120-prompt evaluation, 1.7% of the final model's articles mention a year later than the requested date, against 7.5% of real articles (which legitimately mention future events), and none mention a known later event (gate G6).

## 4. Qualitative Examples

The examples show the same pattern as the numbers: the fine-tuned model sounds like the outlet but invents what it says, and grounding fixes the facts only when retrieval finds the right story. All excerpts are model outputs on held-out test headlines (`reports/prompts/examples.md` and `reports/eval/`); the factual errors are marked in brackets.

**Example 1. Convincing style, invented facts (express.co.uk, sport, 30 May 2018).** Headline: *"Liverpool news: Jurgen Klopp has big reason for wanting Nabil Fekir after Fabinho transfer"*. The final model writes:

> Liverpool are set to confirm the sale of their second signing from Porto, with defender Fabinho having left by mutual consent. And it is expected that Portuguese winger Nabil Fekir will be next on Klopp’s list as he seeks a third Premier League title in five years.

The Express's short, punchy transfer-news register is right, and this article was classified as the Express. The facts are wrong: Fabinho was a signing from Monaco, not a sale; Fekir is a French midfielder at Lyon; and Liverpool had not won a Premier League title at that point.

**Example 2. Real names in the wrong roles (theguardian.com, politics, 31 May 2018).** Headline: *"Turnbull pulls live export bill after Sussan Ley signals intent to back Labor ban"*. The model writes in the Guardian's measured, attributed style ("Ms Ley told ABC News this morning…") but calls Sussan Ley the Environment Minister and asks "Prime Minister Scott Morrison" for approval. [In May 2018 Malcolm Turnbull was Prime Minister; Morrison took over in August 2018.] The text is fluent and plausible, which is exactly what makes it risky.

**Example 3. An invented expert (mirror.co.uk, science and tech, 30 May 2018).** Headline: *"How to find out if someone screenshots your Instagram photos and videos"*. The adapter's article quotes "Dr Paul Sutherland from Leeds University", an "assistant professor" in computer science. No such person appears in any source. An invented expert with an institution attached is the most credible-looking kind of hallucination.

**Example 4. Grounding on the wrong sources (same Instagram request).** Retrieval found only two loosely related sources: a Daily Mail story about Princess Eugenie's Instagram posts and a New York Post story about Facebook's privacy policy. The grounded P4 article reaches 62% supported sentences, the best score of any variant, but it is about Princess Eugenie and Facebook, not about screenshots:

> Princess Eugenie amused fans with a light-hearted Instagram post that showcased her playful side during a recent royal engagement… [S1]

This is the failure behind the drop in headline similarity in section 3: a high supported share can hide an article that answers the wrong question.

**Example 5. Degeneration before the decoding fix (dailymail.co.uk, sport).** With temperature 0.8 and no repetition penalty, the full model looped on 38% of articles. Headline: *"Arsenal offer Aaron Ramsey new five-year contract…"*:

> Ramsey has been out of action since January 16, having not scored a league goal since then. He is out of contract at the end of this season… Ramsey has been out of action since January 16, having not scored a league goal since then. He is out of contract…

90% of this article is repeated text. With the repetition penalty of 1.1, no article looped.

**Example 6. Instruction prompts lose the outlet's voice (same Instagram request).** P1 to P3 all open with variations of "In an age where digital privacy is increasingly under threat…", a generic essay register that the style classifier does not attribute to the Mirror. The real Mirror article opens with "Instagram, by nature, is a playground where we can get inspiration and have a snoop at the lives of others", in a chatty tabloid voice.

> **[PLACEHOLDER]** Add one side-by-side screenshot from the demo app: the migration headline ("Migrant boat arrivals reach record high") for the Daily Mail, the Guardian and USA Today, with the compass and quoted bias bullets. The stories are in \`app/showcase/\`, so the app shows them in showcase mode without a GPU.

## 5. Ethical Considerations

### 5.1 Dual-Use Risk

The technology in this project is dual-use. The same system that lets us analyse how each outlet writes can also generate fake news that looks real: an article in the voice of a named newspaper, about a real date and real people. A tool that measures style well is, by construction, a tool that imitates it well. For this reason the project starts from one premise: the platform measures and shows bias, it does not endorse it. It describes how outlets differ, with sources and uncertainty, and it never ranks outlets as good or bad or presents a generated text as news.

### 5.2 Data Bias

The corpus carries biases from the way it was built. Choosing six outlets (dailymail.co.uk, express.co.uk, mirror.co.uk, nypost.com, theguardian.com and usatoday.com) decides which ideological perspectives are represented and which are absent. The selection was driven by what CC-News covers well, not by a representative sample of the press: some outlets block the crawler, and paywalled outlets provide only their free text. The corpus is also English-only, four of the six outlets are British, and the usable window is January 2017 to July 2018.

Differences in volume between outlets would push the model towards the outlet with the most articles. We limited this by capping training data at 1,500 articles per outlet; five outlets reached the cap and the New York Post had 1,276. Topics were not balanced: sport (2,779 articles) and entertainment (1,809) outweigh business (568), so the model may associate some outlets with some topics rather than with a style. Wire copy from agencies such as AP and Reuters, which appears under several outlets and blurs their styles, was detected and removed during cleaning (36,778 articles).

### 5.3 Measuring Bias Without Ground Truth

There is no objective label for political bias. The project therefore relies on external classifications. Ad Fontes Media rates outlets on two axes, political bias (left to right) and reliability. AllSides measures political orientation only, on a five-point scale from left to right. Both scales have limitations: they were designed for the US media landscape and fit British outlets less well, they reduce ideology to a single left–right axis, and they are criticised from both ends of the spectrum. Ratings also change over time, so each one must be cited with the date it was consulted. In our platform these ratings are shown as labels with their source, never as ground truth about an individual article. The article-level compass in the demo comes from another language model (Claude), so it is a second opinion that must be read together with the quoted words that justify it.

### 5.4 Hallucination and Misinformation

The model can fabricate facts, figures, quotes and sources, and present them in the authoritative tone of journalism, which makes them more credible. Our results confirm the risk. The fine-tuned model invents quotes at the same rate as the base model (1.7 per article), and in our examples it created a university expert who does not exist and placed real politicians in the wrong offices (section 4). Conditioning on a specific date makes this worse, because it allows the generation of "news" about a particular day.

Our approach, as the project brief requires, is to anchor content to real articles retrieved from the corpus and to check each claim against them. Grounding the prompt in retrieved sources raised the share of supported sentences from 3% to 21% and cut unsupported numbers from 49% to 14% (section 3). It is not a complete solution: only 25% of test headlines had enough same-event sources, and with the wrong sources the model writes about the wrong story. For the platform we therefore use retrieval to check text rather than to write it: the NLI fact-check runs on the generated article and flags unsupported sentences, numbers and quotes, which are never presented as fact.

### 5.5 Outlet Impersonation

The most dangerous risk is impersonation: an AI-generated text written in the tone of a real outlet could be attributed to that outlet. To prevent this, every generated text carries a visible label. The demo app shows "AI-generated in the style of [outlet]. Not a real article." on each article, and a page notice that every article is AI-generated for a university project and is not real news. No logos, mastheads or names of real journalists are reproduced, and outlet names are presented as "in the style of". The system stays within a closed, academic environment: the fine-tuned adapters and the training data are kept in a private Hugging Face organisation, and no generated article is published. One gap remains: exported text carries no machine-readable mark or watermark.

### 5.6 Licensing and Data Provenance

All training and test articles come from CC-News, the news collection of Common Crawl, accessed through the Hugging Face dataset `vblagoje/cc_news`: 708,241 English articles from January 2017 to December 2019, extracted with the news-please library. (`stanford-oval/ccnews` was evaluated in `docs/research.md` but not used.) Common Crawl is a non-profit that publishes a free crawl of the public web. Its crawler respects `robots.txt`, so articles were collected only where the outlets allowed crawling at the time. We did not scrape any site ourselves: a scraping tool (Scrapling) was considered for filling coverage gaps but was not used. Cleaning kept 358,252 of the 708,241 rows (50.6%) before outlet selection; among other steps it dropped 36,778 wire-copy articles and 13,075 syndicated titles.

The copyright of every article remains with its outlet. The Hugging Face dataset lists its license as unknown, so we treat the text as copyrighted material used for non-commercial academic research, and we cite the source. We do not redistribute it. Raw and processed data are git-ignored and stored only in the team's private Hugging Face dataset (`advai-news-team/advai-news-data`), and the adapters, which encode each outlet's voice, are not published.

The other components are documented in the same way. The base model, Qwen3-1.7B-Base, is released under the Apache 2.0 license. The fact-check uses the open NLI model `cross-encoder/nli-deberta-v3-base`. The demo app sends generated articles, not training data, to the Claude API for the bias analysis. Each processing step is reproducible from the repository: cleaning (`notebooks/02_cleaning_pipeline.ipynb`), dataset construction (`scripts/build_training_set.py`, seed 42, outlet list and counts in `build_info.json`) and the held-out test snapshots 2018-05 and 2018-07.

> **[CHECK]** If the report should name a legal basis, the closest one in the EU is the text-and-data-mining exception for scientific research (Article 3 of Directive (EU) 2019/790). Confirm with the course staff before stating it.

### 5.7 Risk and Mitigation Summary

| Risk | What could happen | Mitigation | Status in this project |
| --- | --- | --- | --- |
| Use for misinformation | Generated articles are passed off as real news | Closed academic use; nothing published; adapters kept private | In place |
| Outlet impersonation | A text is attributed to the real outlet | Visible AI label on every article; no logos, mastheads or journalists' names | In place; no machine-readable mark yet |
| Hallucinations | Invented facts, numbers, quotes or experts | Retrieval grounding and an NLI fact-check that flags unsupported sentences, numbers and quotes | Grounding tested (supported 3% → 21%); limited by retrieval coverage (25%) |
| Bias in the data | Some perspectives over- or under-represented | Capped and near-balanced sample per outlet (1,276–1,500); wire copy removed; selection and skew documented | In place; topics remain unbalanced |
| Bias with no ground truth | Bias claims rest on our own judgement | External ratings (AllSides, Ad Fontes Media), cited with their limitations and date | In place: Ad Fontes (5 of 6 outlets) and AllSides (5 of 6), cited with date |
| Regulatory non-compliance | AI-generated text not disclosed as such | Alignment with the transparency duties of Article 50 of the EU AI Act (visible disclosure of AI-generated content) | Visible label in place; machine-readable marking missing |
| Licensing and copyright | Use of copyrighted articles beyond what is allowed | Non-commercial research use; documented provenance (CC-News via Common Crawl, which respects `robots.txt`); no redistribution | In place |
| Personal data | False claims about real, named people | Fact-check flags unsupported claims; generated text never published | Partly in place; no refusal rule for defamatory prompts |

## 6. Discussion

### 6.1 Key Findings

1. **A small model can learn outlet style with QLoRA.** A 1.7B-parameter model with adapters on about 1% of its parameters, trained on free Colab T4 GPUs, raised outlet-style accuracy from 0.39 to 0.75, close to the 0.85 the same classifier reaches on real articles, and passed all seven automatic gates. In a blind check by one rater, 78% of its articles were taken for real ones.
2. **Data volume mattered more than architecture choices.** The four layer-freezing configurations differed little at 2,000 articles (style accuracy 0.40–0.47). Training on all 8,776 articles lifted it to 0.65, and better decoding to 0.75.
3. **Decoding settings are part of the model.** The same adapter failed the degeneration gate (38% looping articles) at temperature 0.8 and passed it (0% looping) at temperature 0.7 with a repetition penalty of 1.1. Reporting a model without its decoding settings is incomplete.
4. **Style comes from fine-tuning, facts come from grounding, and neither gives the other.** Prompting an instruction model never got above 0.37 style accuracy, and the fine-tuned model was no more factual than the base model. Only grounding in retrieved sources moved the factuality numbers (supported sentences 3% to 21%, unsupported numbers 49% to 14%).
5. **Retrieval, not the prompt, limits grounding.** Only 25% of test headlines had two or more same-event sources in the corpus, and with off-topic sources the grounded model wrote about the wrong story.
6. **Imitation is uneven across outlets.** The adapter imitated the Express and the Mirror best (0.85 each, from 0.10–0.15 for the base model) and USA Today least well (0.60). The base model already wrote closest to the Guardian. On the political compass, generated articles leaned only mildly and followed the topic more than the outlet.

### 6.2 Limitations

- **Human evaluation is thin.** Only one of three blind rating sheets was completed, so the human results in section 1.2 come from one rater who is also on the team, harm (H3) cannot be confirmed by a second rater, and agreement (H4) cannot be measured.
- **Small samples.** The main evaluation uses 20 prompts per outlet and the prompt-style experiment 30 requests (5 per outlet). Only large effects are detectable, and per-outlet differences under about 0.15 are noise.
- **One automatic style judge.** Style accuracy comes from one outlet classifier, which partly learns topic as well as style. A high score means "classifiable as the outlet", not "indistinguishable from it".
- **Strict and noisy factuality metric.** NLI on 800-character source snippets marks real articles only 5% supported and about 10% of all sentences as contradicted. The numbers compare variants; they are not truth rates.
- **Narrow corpus.** Six outlets, English only, four of them British, and articles from January 2017 to July 2018. The findings may not hold for other outlets, languages or periods.
- **Bias analysis is not yet validated.** The Express and the Mirror each have only one external rating, the two scales disagree on how far apart the outlets are, and the article-level compass comes from another language model, applied to only 2 to 3 political articles per outlet. The compass suggests the model copies framing more than political lean, but the sample is too small to confirm it.
- **One model size, one seed.** All results are for Qwen3-1.7B with one training seed. A larger model might cite sources and follow grounding instructions far better (only 10% of grounded sentences carried a citation).
- **Shorter articles.** The final model writes a median of 249 words against 444 for real articles, and sticks less closely to the headline (similarity 0.16 against 0.27).

### 6.3 Lessons Learned

- **Fix the evaluation before training.** Writing the gates and thresholds down first (`docs/evaluation_plan.md`) meant the G4 failure had a prescribed fix, not an excuse, and stopped us from choosing metrics after seeing results.
- **Change one thing at a time.** Comparing P1 to P2 to P3 to P4 in pairs, with bootstrap intervals, is what showed that only grounding had a clear effect; a single "best prompt" comparison would have hidden it.
- **Check retrieval coverage before building on it.** Only a quarter of test headlines turned out to have usable sources. Counting same-event sources before choosing outlets and dates would have shaped both the data selection and the grounded design.
- **Free GPUs need defensive engineering.** Colab sessions dropped and accounts ran out of GPU quota (from 10 December one team account got no GPU on any attempt). Detached training, automatic resumption and a checkpoint backup to Hugging Face every 25 steps meant no run was lost.
- **Measure the real articles too.** Running every metric on real articles gave each number a reference point: 0.85 for style, 5% for supported sentences. Without it, many results would have looked worse or better than they are.
- **Ethics shapes the design, not only the report.** Labelling every output, keeping adapters private and using retrieval to check rather than to write were decisions made early, and they changed what the platform shows.

> **[PLACEHOLDER]** Add one or two lessons about teamwork and planning from each team member.

## 7. References

### Model performance on Weights & Biases

Training and evaluation results are logged to Weights & Biases. Each run has its loss and learning-rate curves, its settings (including speed and GPU memory), the gate and metric tables, and sample generations. A "comparison" run puts all configurations side by side. Project: [https://wandb.ai/adv-ai/adv-ai](https://wandb.ai/adv-ai/adv-ai) (team `adv-ai`, project `adv-ai`, run group `qlora-qwen3-1.7b`). The same numbers are in the repository under `reports/training_runs/` and `reports/eval/<run>/report.md`.

### Reference list (APA 7th edition)

> **[CHECK]** Author lists of papers with more than 20 authors (Brown et al., Lhoest et al., Wolf et al.) follow APA's rule of the first 19 names, an ellipsis and the last name; they were written from the papers' standard citations, so check them against the PDFs. The W&B project must be public, or the professor invited to the `adv-ai` team, before the link works for them.

Ad Fontes Media. (n.d.-a). *Daily Mail bias and reliability*. Retrieved December 13, 2026, from https://adfontesmedia.com/daily-mail-bias-and-reliability/

Ad Fontes Media. (n.d.-b). *The Guardian bias and reliability*. Retrieved December 13, 2026, from https://adfontesmedia.com/the-guardian-bias-and-reliability/

Ad Fontes Media. (n.d.-c). *The Mirror bias and reliability*. Retrieved December 13, 2026, from https://adfontesmedia.com/mirror-bias-and-reliability/

Ad Fontes Media. (n.d.-d). *New York Post bias and reliability*. Retrieved December 13, 2026, from https://adfontesmedia.com/new-york-post-bias-and-reliability/

Ad Fontes Media. (n.d.-e). *USA Today bias and reliability*. Retrieved December 13, 2026, from https://adfontesmedia.com/usa-today-bias-and-reliability/

AllSides. (n.d.). *AllSides media bias ratings*. Retrieved December 13, 2026, from https://www.allsides.com/media-bias/ratings

Anthropic. (2026). *Claude* (Opus 5.5 version) [Large language model]. https://www.anthropic.com/claude

Biewald, L. (2020). *Experiment tracking with Weights and Biases* [Computer software]. https://wandb.ai

Blagojevic, V. (n.d.). *cc_news* [Data set]. Hugging Face. https://huggingface.co/datasets/vblagoje/cc_news

Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., Agarwal, S., Herbert-Voss, A., Krueger, G., Henighan, T., Child, R., Ramesh, A., Ziegler, D. M., Wu, J., Winter, C., … Amodei, D. (2020). Language models are few-shot learners. *Advances in Neural Information Processing Systems, 33*, 1877–1901.

Cohen, J. (1968). Weighted kappa: Nominal scale agreement with provision for scaled disagreement or partial credit. *Psychological Bulletin, 70*(4), 213–220. https://doi.org/10.1037/h0026256

Common Crawl. (2016). *News dataset available* [Blog post]. https://commoncrawl.org/blog/news-dataset-available

Cross-Encoder. (n.d.). *nli-deberta-v3-base* [Model]. Hugging Face. https://huggingface.co/cross-encoder/nli-deberta-v3-base

Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient finetuning of quantized LLMs* (arXiv:2305.14314). arXiv. https://arxiv.org/abs/2305.14314

Dhuliawala, S., Komeili, M., Xu, J., Raileanu, R., Li, X., Celikyilmaz, A., & Weston, J. (2024). Chain-of-verification reduces hallucination in large language models. In *Findings of the Association for Computational Linguistics: ACL 2024* (pp. 3563–3578). Association for Computational Linguistics. https://aclanthology.org/2024.findings-acl.212/

Directive (EU) 2019/790 of the European Parliament and of the Council of 17 April 2019 on copyright and related rights in the Digital Single Market. (2019). *Official Journal of the European Union, L 130*, 92–125. http://data.europa.eu/eli/dir/2019/790/oj

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.

Hamborg, F., Meuschke, N., Breitinger, C., & Gipp, B. (2017). news-please: A generic news crawler and extractor. In *Proceedings of the 15th International Symposium of Information Science* (pp. 218–223).

He, P., Gao, J., & Chen, W. (2023). *DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing* (arXiv:2111.09543). arXiv. https://arxiv.org/abs/2111.09543

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). *LoRA: Low-rank adaptation of large language models* (arXiv:2106.09685). arXiv. https://arxiv.org/abs/2106.09685

IE University. (2026). *Group project: Advanced AI* [Unpublished course brief].

Keskar, N. S., McCann, B., Varshney, L. R., Xiong, C., & Socher, R. (2019). *CTRL: A conditional transformer language model for controllable generation* (arXiv:1909.05858). arXiv. https://arxiv.org/abs/1909.05858

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems, 33*, 9459–9474.

Lhoest, Q., Villanova del Moral, A., Jernite, Y., Thakur, A., von Platen, P., Patil, S., Chaumond, J., Drame, M., Plu, J., Tunstall, L., Davison, J., Šaško, M., Chhablani, G., Malik, B., Brandeis, S., Le Scao, T., Sanh, V., Xu, C., Patry, N., … Wolf, T. (2021). Datasets: A community library for natural language processing. In *Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing: System Demonstrations* (pp. 175–184). Association for Computational Linguistics.

Madaan, A., Tandon, N., Gupta, P., Hallinan, S., Gao, L., Wiegreffe, S., Alon, U., Dziri, N., Prabhumoye, S., Yang, Y., Gupta, S., Majumder, B. P., Hermann, K., Welleck, S., Yazdanbakhsh, A., & Clark, P. (2023). *Self-Refine: Iterative refinement with self-feedback* (arXiv:2303.17651). arXiv. https://arxiv.org/abs/2303.17651

Mangrulkar, S., Gugger, S., Debut, L., Belkada, Y., Paul, S., & Bossan, B. (2022). *PEFT: State-of-the-art parameter-efficient fine-tuning methods* (Version 0.22.0) [Computer software]. GitHub. https://github.com/huggingface/peft

OpenAI. (n.d.). *Supervised fine-tuning* [API documentation]. Retrieved December 9, 2026, from https://developers.openai.com/api/docs/guides/supervised-fine-tuning

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Qwen Team. (2025a). *Qwen3-1.7B-Base* [Model]. Hugging Face. https://huggingface.co/Qwen/Qwen3-1.7B-Base

Qwen Team. (2025b). *Qwen3 technical report* (arXiv:2505.09388). arXiv. https://arxiv.org/abs/2505.09388

Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act). (2024). *Official Journal of the European Union*. http://data.europa.eu/eli/reg/2024/1689/oj

Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval, 3*(4), 333–389. https://doi.org/10.1561/1500000019

Shahroz, R., Tang, D., Li, P., Wang, K., & Chen, T. (2025). ORAL: Prompting your large-scale LoRAs via conditional recurrent diffusion. In *Findings of the Association for Computational Linguistics: EMNLP 2025* (pp. 1357–1370). Association for Computational Linguistics. https://aclanthology.org/2025.findings-emnlp.71/

Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q. V., & Zhou, D. (2022). Chain-of-thought prompting elicits reasoning in large language models. *Advances in Neural Information Processing Systems, 35*, 24824–24837.

Weng, L. (2021, January 2). *Controllable neural text generation*. Lil'Log. https://lilianweng.github.io/posts/2021-01-02-controllable-text-generation/

Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T., Louf, R., Funtowicz, M., Davison, J., Shleifer, S., von Platen, P., Ma, C., Jernite, Y., Plu, J., Xu, C., Le Scao, T., Gugger, S., … Rush, A. M. (2020). Transformers: State-of-the-art natural language processing. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations* (pp. 38–45). Association for Computational Linguistics. https://doi.org/10.18653/v1/2020.emnlp-demos.6

Yoo, J., & Shin, Y. (2025). Fair or framed? Political bias in news articles generated by LLMs. In *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing* (pp. 16904–16930). Association for Computational Linguistics. https://aclanthology.org/2025.emnlp-main.856/
