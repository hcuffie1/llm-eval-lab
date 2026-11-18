# Results

Data: SIMULATED systems with known quality on real SQuAD 2.0 questions (`--simulate`). 300 questions (150 answerable, 150 unanswerable) from 35 Wikipedia articles, answered over a corpus of 1,204 paragraphs. Judge: `claude-opus-5-5`.

## 1. Retrieval (BM25, answerable questions)

| recall@1 | recall@3 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| 79.3% | 90.0% | 93.3% | 94.7% | 0.854 |

SQuAD questions were written by people looking at the paragraph, so they share a lot of words with it. That makes lexical retrieval easier here than on real enterprise documents.

## 2. Systems

| system | model | k | prompt | accuracy [95% CI] | answerable acc. | EM | F1 | hallucination | false abstain | sent to judge | $ per 1k Qs | p50 latency |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| haiku-k3 | claude-haiku-5-5 | 3 | grounded | 69.7% [63%, 76%] | 70.0% | 46.0% | 58.7% | 30.7% | 5.3% | 24.3% | 0.00 | 0.70s |
| sonnet-k3 | claude-sonnet-5-5 | 3 | grounded | 73.3% [68%, 79%] | 72.0% | 44.0% | 61.7% | 25.3% | 5.3% | 25.3% | 0.00 | 1.65s |
| haiku-k1 | claude-haiku-5-5 | 1 | grounded | 66.7% [61%, 73%] | 65.3% | 46.0% | 57.6% | 32.0% | 5.3% | 24.3% | 0.00 | 0.49s |
| haiku-k3-no-abstain | claude-haiku-5-5 | 3 | no_abstain | 38.3% [33%, 45%] | 76.7% | 49.3% | 64.8% | 100.0% | 0.0% | 25.3% | 0.00 | 0.70s |

Accuracy counts an abstention as correct only on unanswerable questions. Hallucination = answered a question whose answer is not in the corpus. Intervals resample whole articles. EM and F1 are the standard SQuAD string metrics on answerable questions, shown to compare with the judge-based accuracy.

![Systems](figures/systems.png)

## 3. Where the misses come from (answerable questions)

| system | correct | generation_miss | retrieval_miss |
|---|---|---|---|
| haiku-k3 | 70.0% | 24.0% | 6.0% |
| sonnet-k3 | 72.0% | 21.3% | 6.7% |
| haiku-k1 | 65.3% | 21.3% | 13.3% |
| haiku-k3-no-abstain | 76.7% | 17.3% | 6.0% |

A generation miss had the right paragraph in its context and still answered wrong. A retrieval miss never saw it. The fix for each is different: a better model or prompt, or a better retriever.

## 4. Is each change better than `haiku-k3`?

| candidate | accuracy change | 95% CI (clustered) | clustered / naive CI width | McNemar p | wins / losses | hallucination change | items to detect 3 pp | verdict |
|---|---|---|---|---|---|---|---|---|
| sonnet-k3 | +3.7 pp | [-2.4 pp, +9.7 pp] | 1.04 | 0.266 | 46 / 35 | -5.3 pp | 2,353 | inconclusive |
| haiku-k1 | -3.0 pp | [-9.6 pp, +3.2 pp] | 1.01 | 0.407 | 42 / 51 | +1.3 pp | 2,702 | inconclusive |
| haiku-k3-no-abstain | -31.3 pp | [-39.2 pp, -23.1 pp] | 1.15 | <0.001 | 25 / 119 | +69.3 pp | 4,184 | worse |

Verdict rule: **better** if the whole interval is above 0; **non-inferior** if it stays above -2 pp; **worse** if it is entirely below that; otherwise **inconclusive**. Wins and losses are the discordant questions McNemar uses: only questions where the two systems disagree say anything about which is better. The last numeric column is how many questions a rerun would need for 80% power, given how often the pair disagrees.

## 5. Can the judge be trusted?

24.8% of answers went to the judge; the rest were graded by exact match or abstention rules.

Against 100 simulated human labels (the simulator's truth): agreement 88.0%, Cohen's kappa 0.76, sensitivity 84.0% (says correct when it is), specificity 92.0% (says incorrect when it is).

| system | accuracy as judged | corrected for judge error | 95% CI | true (simulator) |
|---|---|---|---|---|
| haiku-k3 | 69.7% | 70.9% | [64%, 77%] | 68.0% |
| sonnet-k3 | 73.3% | 75.1% | [69%, 81%] | 73.3% |
| haiku-k1 | 66.7% | 67.2% | [61%, 73%] | 65.7% |
| haiku-k3-no-abstain | 38.3% | 40.0% | [34%, 46%] | 36.7% |

The correction (Rogan-Gladen) solves for the accuracy that, passed through a judge with these error rates, would produce what we observed. Its interval resamples the labels too, so it carries the uncertainty about the judge.

## 6. Run-to-run variation (`haiku-k3`)

100 questions asked 5 times each. Accuracy by repeat: 63.0%, 58.0%, 61.0%, 59.0%, 66.0%. 18.0% of questions were graded right on some calls and wrong on others. Between-question variance 0.198 vs within-question 0.041 (ICC 0.83).

Current Claude models don't take a temperature setting, so the same prompt can give different answers on different calls. When most variance sits between questions, adding questions narrows the interval far more than repeating the same ones.
