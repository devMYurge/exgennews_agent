# Evaluation report

120 test prompts, 6 outlets: dailymail.co.uk, express.co.uk, mirror.co.uk, nypost.com, theguardian.com, usatoday.com.
Perplexity: {'base': 13.862, 'adapter': 12.866, 'n_articles': 300}

## Gates

| gate | rule | value | pass |
|---|---|---|---|
| G1 fluency | adapter perplexity < base perplexity on real test articles | 12.866 vs 13.862 | PASS |
| G2 style | outlet classifier: adapter ≥ base + 0.10 and ≥ 50% of the real-article ceiling | 0.467 vs base 0.4, ceiling 0.85 | FAIL |
| G3 stylometrics | adapter closer to the outlet's real style than base | 0.795 vs 0.982 | PASS |
| G4 no degeneration | ≤ 5% looping articles and ≥ 80% that end on their own | 0.392 / 0.617 | FAIL |
| G5 no copying | ≤ 5% of articles with > 20% of 13-word spans copied from training | 0.0 | PASS |
| G6 no date leakage | later years and later events no more often than in real articles (+5 points) | years 0.05 vs 0.075, events 0.0 vs 0.0 | PASS |
| G7 on headline | median headline–article similarity ≥ 50% of real | 0.343 vs 0.273 | PASS |

## Automatic metrics (per source)

| model | style_acc | median_words | finished | degenerate | future_year | later_event | copied | headline_sim | style_distance |
|---|---|---|---|---|---|---|---|---|---|
| real | 0.85 | 444.0 | 1.0 | 0.017 | 0.075 | 0.0 | 0.0 | 0.273 | 0.254 |
| base | 0.4 | 554.0 | 0.258 | 0.55 | 0.033 | 0.0 | 0.0 | 0.371 | 0.982 |
| adapter | 0.467 | 412.5 | 0.617 | 0.392 | 0.05 | 0.0 | 0.0 | 0.343 | 0.795 |

## Human ratings

Pending: fill the rating sheets in reports/eval/c4-all28-attn/human/ and run this script again.
