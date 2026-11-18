# llm-eval-lab

Is the new version of an LLM system actually better, and how sure are you?

This repo evaluates a retrieval-augmented question-answering system the way you'd evaluate a product change: on a fixed set of questions with known answers, with paired comparisons, honest intervals, and a check on the grader itself. It compares four versions of a RAG system built on Claude: a small model, a bigger model, less retrieved context, and a prompt that removes permission to say "I don't know."

The questions come from SQuAD 2.0. Half of them can be answered from the documents and half can't, so the eval measures accuracy and hallucination at the same time. Every statistic is first checked on simulated systems whose true quality is known, then run on real model output.

## Headline results

<!-- RESULTS:START -->
_Last run on: SIMULATED systems with known quality on real SQuAD 2.0 questions (`--simulate`)._

- Baseline `haiku-k3`: 69.7% accuracy, 30.7% hallucination on unanswerable questions.
- `sonnet-k3`: accuracy +3.7 pp [-2.4 pp, +9.7 pp], hallucination -5.3 pp, verdict **inconclusive**.
- `haiku-k1`: accuracy -3.0 pp [-9.6 pp, +3.2 pp], hallucination +1.3 pp, verdict **inconclusive**.
- `haiku-k3-no-abstain`: accuracy -31.3 pp [-39.2 pp, -23.1 pp], hallucination +69.3 pp, verdict **worse**.
- Judge vs simulated human labels: kappa 0.76; correcting for judge error moves baseline accuracy from 69.7% to 70.9%.
- Repeating the same 100 questions 5 times: 18.0% of questions flip between right and wrong.
<!-- RESULTS:END -->

Full tables and the chart: [`reports/live/RESULTS.md`](reports/live/RESULTS.md) for the live run, [`reports/simulated/RESULTS.md`](reports/simulated/RESULTS.md) for the offline demo.

## What it measures, in order

**1. Retrieval.** BM25 over all 1,204 paragraphs in the SQuAD 2.0 dev set. Every question was written against one paragraph, so recall@k and MRR are exact.

**2. Each system.** Accuracy, hallucination rate (answering a question the documents can't answer), false abstention (refusing one they can), exact match and F1, cost per 1,000 questions, and latency. Intervals resample whole Wikipedia articles, because questions about the same article succeed and fail together.

**3. Where misses come from.** Every wrong answer to an answerable question is either a generation miss (the right paragraph was in context) or a retrieval miss (it never was). The fixes are different, so the split tells you what to work on.

**4. Is each change better?** A paired comparison against the baseline on the same questions: the accuracy change with a clustered bootstrap interval, McNemar's exact test on the questions where the two systems disagree, the change in hallucination, and how many questions a rerun would need to detect a 3-point difference with 80% power. Each candidate gets a verdict: better, non-inferior, worse, or inconclusive.

**5. Can the judge be trusted?** Exact match decides the easy cases. An LLM judge (structured JSON output, a written rubric, references only) decides the rest. You label a random sample of the judged answers yourself, blind to the judge, and the report measures the judge's agreement with you (Cohen's kappa, sensitivity, specificity). Then it corrects each system's accuracy for the judge's error rates.

**6. Run-to-run variation.** The same 100 questions go to the baseline 5 times. The report shows how many questions flip between right and wrong, and how the variance splits between "some questions are hard" and "the same question gets different answers." That split tells you whether to spend budget on more questions or more repeats.

## Design choices worth knowing

- **Cheap graders first.** Unanswerable questions are graded by whether the system abstained. Exact matches are trusted outright, because exact match can miss a correct paraphrase but never accepts a wrong answer. Only the remaining answers, about a quarter, go to the judge. That cuts cost, and it means the judge is calibrated on exactly the cases it grades.
- **Paired and clustered.** Every system answers the same questions, so comparisons use per-question differences, which removes question difficulty from the noise. Resampling by article keeps correlated questions together.
- **Power up front.** 300 questions sounds like a lot. The power column shows it can reliably detect differences of around 10 points, not 3, which is why most model swaps come back inconclusive at this size.
- **Measurement error is part of the result.** A judge that says "correct" too easily inflates every system's accuracy. The Rogan-Gladen correction removes that, and its interval includes uncertainty about the judge.
- **No temperature knob.** Current Claude models don't take a temperature setting, so repeat variation is measured directly instead of being set to zero.
- **Reproducible without a key.** Every live call is cached, and the run files in `runs/live/` are committed, so `make report` recomputes every number with no API calls.

## Run it

```bash
make install     # installs the package, the Anthropic SDK and pytest
make test        # 12 tests, each against a known answer
make demo        # offline: real questions, simulated systems with known quality
make estimate    # prints the live cost estimate and calls nothing

export ANTHROPIC_API_KEY=...
make run         # live run, about $5 with the default config
make label       # label 100 judged answers yourself, blind to the judge
make report      # recompute everything from saved runs, including judge calibration
```

Change the systems, judge, sample size or repeats in `configs/default.json`.

## Layout

```
src/evallab/
  data.py        SQuAD 2.0 download, corpus, fixed-seed sampling, a toy set for tests
  retrieval.py   BM25, recall@k, MRR
  grading.py     SQuAD normalization, EM/F1, abstention, routing, the judge prompt and schema
  providers.py   Claude API client with a disk cache; a simulator with known quality
  systems.py     RAG system specs, prompts, running and grading one system
  stats.py       Wilson, clustered bootstrap, McNemar, power, kappa, Rogan-Gladen, repeat variance
  analysis.py    per-system summary, error attribution, paired comparison and verdict
  figures.py     report chart
scripts/run_eval.py   runs the eval and writes the report
scripts/label.py      blind human labeling for judge calibration
tests/                12 tests
```

## Data

Rajpurkar, Jia and Liang, "Know What You Don't Know: Unanswerable Questions for SQuAD," ACL 2018. SQuAD 2.0 is CC BY-SA 4.0. It downloads to `data/` on first run and isn't committed.

## License

MIT
