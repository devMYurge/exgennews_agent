# Prompt styles: results

30 requests (6 outlets). Each style wrote the same requests with the same sampling. Retrieval: BM25, up to 4 sources from other outlets dated up to 2 days before the request, minimum score 12.0; 3.13 sources per request on average.

Only test headlines with at least 2 same-event sources were used, so that grounding can be tested at all. That is 229 of 900 test headlines; on the rest, P4 and P5 would have little to ground on.

## Style and quality

| variant | n | style_acc | style_distance | median_words | finished | degenerate | headline_sim | future_year | copied |
|---|---|---|---|---|---|---|---|---|---|
| real | 30 | 0.8 | 0.465 | 370.5 | 1.0 | 0.033 | 0.296 | 0.0 | 0.0 |
| base · P0_control_codes | 30 | 0.433 | 0.845 | 353.0 | 0.667 | 0.0 | 0.205 | 0.0 | 0.0 |
| adapter · P0_control_codes | 30 | 0.5 | 0.551 | 262.0 | 0.967 | 0.0 | 0.168 | 0.133 | 0.0 |
| instruct · P1_instruction | 30 | 0.367 | 1.224 | 249.0 | 1.0 | 0.0 | 0.299 | 0.0 | 0.0 |
| instruct · P2_persona_rules | 30 | 0.233 | 1.121 | 237.0 | 1.0 | 0.0 | 0.315 | 0.0 | 0.0 |
| instruct · P3_few_shot | 30 | 0.3 | 1.458 | 260.0 | 1.0 | 0.0 | 0.302 | 0.0 | 0.0 |
| instruct · P4_rag_grounded | 30 | 0.333 | 1.614 | 256.5 | 1.0 | 0.0 | 0.228 | 0.0 | 0.0 |
| instruct · P5_plan_then_write | 30 | 0.3 | 2.204 | 239.0 | 0.967 | 0.033 | 0.232 | 0.0 | 0.0 |

## Factuality against the retrieved sources (NLI)

Shares of sentences: supported by some source, contradicted by one, or neither (unverified). `numbers_unsupported` is the share of numbers that appear in no source; `invented_quotes` is quotes of 4+ words per article that appear in no source. `real` is the outlet's own article against the same sources: a human reporter also adds facts that other outlets did not print, so it is a reference, not a ceiling.

| variant | supported | contradicted | unverified | numbers_unsupported | invented_quotes | cited | citation_precision | prompt_tokens | latency_s |
|---|---|---|---|---|---|---|---|---|---|
| real | 0.047 | 0.123 | 0.83 | 0.694 | 2.833 | 0.0 | nan | 0.0 | 0.0 |
| base · P0_control_codes | 0.027 | 0.149 | 0.824 | 0.56 | 1.8 | 0.0 | nan | 44.0 | 10.298 |
| adapter · P0_control_codes | 0.023 | 0.163 | 0.814 | 0.466 | 1.667 | 0.0 | nan | 44.0 | 12.51 |
| instruct · P1_instruction | 0.029 | 0.097 | 0.874 | 0.304 | 0.533 | 0.0 | nan | 102.0 | 5.406 |
| instruct · P2_persona_rules | 0.028 | 0.128 | 0.844 | 0.492 | 1.267 | 0.0 | nan | 155.0 | 4.896 |
| instruct · P3_few_shot | 0.024 | 0.122 | 0.854 | 0.483 | 0.167 | 0.0 | nan | 775.5 | 6.182 |
| instruct · P4_rag_grounded | 0.212 | 0.094 | 0.693 | 0.142 | 0.133 | 0.104 | 0.139 | 902.0 | 6.654 |
| instruct · P5_plan_then_write | 0.211 | 0.074 | 0.715 | 0.106 | 0.033 | 0.067 | 0.048 | 934.0 | 10.652 |

## One change at a time (paired over the same requests)

A difference is `clear` when its bootstrap 95% interval excludes 0. With 30 requests, only large effects are clear.

| change | from | to | metric | difference | 95% interval | n | clear |
|---|---|---|---|---|---|---|---|
| fine-tuning (P0) | base · P0_control_codes | adapter · P0_control_codes | style_hit | 0.067 | [-0.167, 0.300] | 30 | no |
| fine-tuning (P0) | base · P0_control_codes | adapter · P0_control_codes | supported_share | -0.003 | [-0.017, 0.010] | 30 | no |
| fine-tuning (P0) | base · P0_control_codes | adapter · P0_control_codes | unverified_share | -0.01 | [-0.064, 0.041] | 30 | no |
| fine-tuning (P0) | base · P0_control_codes | adapter · P0_control_codes | number_share_unsupported | -0.094 | [-0.246, 0.062] | 30 | no |
| fine-tuning (P0) | base · P0_control_codes | adapter · P0_control_codes | headline_sim | -0.041 | [-0.098, 0.016] | 30 | no |
| rules + persona | P1_instruction | P2_persona_rules | style_hit | -0.133 | [-0.300, 0.033] | 30 | no |
| rules + persona | P1_instruction | P2_persona_rules | supported_share | -0.002 | [-0.016, 0.011] | 30 | no |
| rules + persona | P1_instruction | P2_persona_rules | unverified_share | -0.03 | [-0.073, 0.012] | 30 | no |
| rules + persona | P1_instruction | P2_persona_rules | number_share_unsupported | 0.187 | [-0.008, 0.390] | 30 | no |
| rules + persona | P1_instruction | P2_persona_rules | headline_sim | 0.031 | [-0.003, 0.063] | 30 | no |
| few-shot exemplars | P2_persona_rules | P3_few_shot | style_hit | 0.067 | [-0.100, 0.233] | 30 | no |
| few-shot exemplars | P2_persona_rules | P3_few_shot | supported_share | -0.004 | [-0.013, 0.005] | 30 | no |
| few-shot exemplars | P2_persona_rules | P3_few_shot | unverified_share | 0.01 | [-0.025, 0.044] | 30 | no |
| few-shot exemplars | P2_persona_rules | P3_few_shot | number_share_unsupported | -0.009 | [-0.212, 0.202] | 30 | no |
| few-shot exemplars | P2_persona_rules | P3_few_shot | headline_sim | -0.007 | [-0.040, 0.025] | 30 | no |
| grounding in sources | P2_persona_rules | P4_rag_grounded | style_hit | 0.1 | [-0.067, 0.267] | 30 | no |
| grounding in sources | P2_persona_rules | P4_rag_grounded | supported_share | 0.185 | [0.127, 0.246] | 30 | yes |
| grounding in sources | P2_persona_rules | P4_rag_grounded | unverified_share | -0.151 | [-0.229, -0.073] | 30 | yes |
| grounding in sources | P2_persona_rules | P4_rag_grounded | number_share_unsupported | -0.35 | [-0.518, -0.182] | 30 | yes |
| grounding in sources | P2_persona_rules | P4_rag_grounded | headline_sim | -0.07 | [-0.110, -0.032] | 30 | yes |
| plan, then write | P4_rag_grounded | P5_plan_then_write | style_hit | -0.033 | [-0.200, 0.133] | 30 | no |
| plan, then write | P4_rag_grounded | P5_plan_then_write | supported_share | -0.001 | [-0.075, 0.070] | 30 | no |
| plan, then write | P4_rag_grounded | P5_plan_then_write | unverified_share | 0.022 | [-0.058, 0.106] | 30 | no |
| plan, then write | P4_rag_grounded | P5_plan_then_write | number_share_unsupported | -0.036 | [-0.124, 0.057] | 30 | no |
| plan, then write | P4_rag_grounded | P5_plan_then_write | headline_sim | 0.0 | [-0.036, 0.034] | 30 | no |
