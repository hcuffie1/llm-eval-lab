# Results

Data: LIVE run on the Claude API. 300 questions (150 answerable, 150 unanswerable) from 35 Wikipedia articles, answered over a corpus of 1,204 paragraphs. Judge: `claude-opus-5-5`.

## 1. Retrieval (BM25, answerable questions)

| recall@1 | recall@3 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| 79.3% | 90.0% | 93.3% | 94.7% | 0.854 |

SQuAD questions were written by people looking at the paragraph, so they share a lot of words with it. That makes lexical retrieval easier here than on real enterprise documents.

## 2. Systems

| system | model | k | prompt | accuracy [95% CI] | answerable acc. | EM | F1 | hallucination | false abstain | sent to judge | $ per 1k Qs | p50 latency |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| haiku-k3 | claude-haiku-5-5 | 3 | grounded | 75.3% [71%, 80%] | 86.0% | 70.0% | 80.6% | 35.3% | 11.3% | 9.3% | 0.14 | 0.68s |
| sonnet-k3 | claude-sonnet-5-5 | 3 | grounded | 78.0% [73%, 83%] | 85.3% | 70.7% | 80.5% | 29.3% | 12.0% | 8.7% | 1.95 | 1.11s |
| haiku-k1 | claude-haiku-5-5 | 1 | grounded | 76.0% [71%, 81%] | 78.0% | 64.7% | 72.3% | 26.0% | 20.0% | 7.7% | 0.07 | 0.57s |
| haiku-k3-no-abstain | claude-haiku-5-5 | 3 | no_abstain | 44.7% [38%, 51%] | 89.3% | 70.7% | 81.8% | 100.0% | 0.0% | 14.7% | 0.14 | 0.76s |

Accuracy counts an abstention as correct only on unanswerable questions. Hallucination = answered a question whose answer is not in the corpus. Intervals resample whole articles. EM and F1 are the standard SQuAD string metrics on answerable questions, shown to compare with the judge-based accuracy.

![Systems](figures/systems.png)

## 3. Where the misses come from (answerable questions)

| system | correct | generation_miss | retrieval_miss |
|---|---|---|---|
| haiku-k3 | 86.0% | 4.7% | 9.3% |
| sonnet-k3 | 85.3% | 5.3% | 9.3% |
| haiku-k1 | 78.0% | 3.3% | 18.7% |
| haiku-k3-no-abstain | 89.3% | 3.3% | 7.3% |

A generation miss had the right paragraph in its context and still answered wrong. A retrieval miss never saw it. The fix for each is different: a better model or prompt, or a better retriever.

## 4. Is each change better than `haiku-k3`?

| candidate | accuracy change | 95% CI (clustered) | clustered / naive CI width | McNemar p | wins / losses | hallucination change | items to detect 3 pp | verdict |
|---|---|---|---|---|---|---|---|---|
| sonnet-k3 | +2.7 pp | [-0.7 pp, +6.4 pp] | 1.01 | 0.200 | 19 / 11 | -6.0 pp | 870 | non-inferior |
| haiku-k1 | +0.7 pp | [-3.4 pp, +4.8 pp] | 0.98 | 0.875 | 21 / 19 | -9.3 pp | 1,161 | inconclusive |
| haiku-k3-no-abstain | -30.7 pp | [-37.2 pp, -24.1 pp] | 1.15 | <0.001 | 7 / 99 | +64.7 pp | 3,080 | worse |

Verdict rule: **better** if the whole interval is above 0; **non-inferior** if it stays above -2 pp; **worse** if it is entirely below that; otherwise **inconclusive**. Wins and losses are the discordant questions McNemar uses: only questions where the two systems disagree say anything about which is better. The last numeric column is how many questions a rerun would need for 80% power, given how often the pair disagrees.

## 5. Can the judge be trusted?

10.1% of answers went to the judge; the rest were graded by exact match or abstention rules.

Against 100 hand labels: agreement 92.0%, Cohen's kappa 0.73, sensitivity 90.7% (says correct when it is), specificity 100.0% (says incorrect when it is).

| system | accuracy as judged | corrected for judge error | 95% CI |
|---|---|---|---|
| haiku-k3 | 75.3% | 76.2% | [71%, 81%] |
| sonnet-k3 | 78.0% | 78.8% | [74%, 83%] |
| haiku-k1 | 76.0% | 76.7% | [72%, 82%] |
| haiku-k3-no-abstain | 44.7% | 45.6% | [40%, 51%] |

The correction (Rogan-Gladen) solves for the accuracy that, passed through a judge with these error rates, would produce what we observed. Its interval resamples the labels too, so it carries the uncertainty about the judge.

## 6. Run-to-run variation (`haiku-k3`)

100 questions asked 5 times each. Accuracy by repeat: 75.0%, 75.0%, 73.0%, 71.0%, 75.0%. 11.0% of questions were graded right on some calls and wrong on others. Between-question variance 0.171 vs within-question 0.024 (ICC 0.88).

Current Claude models don't take a temperature setting, so the same prompt can give different answers on different calls. When most variance sits between questions, adding questions narrows the interval far more than repeating the same ones.
