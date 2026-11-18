"""Turn graded rows into the numbers a ship decision needs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import stats


def summarize(df: pd.DataFrame) -> dict:
    """Headline metrics for one system's rows (one repeat)."""
    ans, una = df[df.answerable], df[~df.answerable]
    acc = df.correct.astype(float)
    hall = (~una.abstained).astype(float)            # answered a question with no answer in the corpus
    return {
        "n": len(df),
        "accuracy": acc.mean(),
        "accuracy_ci": stats.bootstrap_mean_ci(acc, df.article),
        "answerable_accuracy": ans.correct.mean(),
        "f1_answerable": ans.f1.mean(),
        "exact_match_answerable": ans.em.mean(),
        "hallucination_rate": hall.mean() if len(una) else np.nan,
        "hallucination_ci": stats.bootstrap_mean_ci(hall, una.article) if len(una) else (np.nan, np.nan),
        "false_abstain_rate": ans.abstained.mean(),
        "judged_share": df.needs_judge.mean(),
        "cost_per_1000": 1000 * (df.cost_usd.sum() / len(df)),
        "judge_cost_per_1000": 1000 * (df.judge_cost_usd.sum() / len(df)),
        "latency_p50": df.latency_s.median(),
        "latency_p95": df.latency_s.quantile(0.95),
    }


def error_attribution(df: pd.DataFrame) -> dict:
    """For answerable questions: right, wrong with the right passage in hand, or wrong because retrieval missed."""
    a = df[df.answerable]
    n = len(a)
    return {"correct": (a.correct).sum() / n,
            "generation_miss": (~a.correct & a.retrieved_gold).sum() / n,
            "retrieval_miss": (~a.correct & ~a.retrieved_gold).sum() / n}


def compare(base: pd.DataFrame, cand: pd.DataFrame, margin: float, mde: float) -> dict:
    """Paired comparison of a candidate against the baseline on the same items."""
    m = base.merge(cand, on="qid", suffixes=("_a", "_b"))
    d = m.correct_b.astype(float) - m.correct_a.astype(float)
    diff = d.mean()
    ci = stats.bootstrap_mean_ci(d, m.article_a)
    naive = stats.bootstrap_mean_ci(d)
    mc = stats.mcnemar(m.correct_a, m.correct_b)
    p_disc = mc["discordant"] / len(m)
    una = m[~m.answerable_a]
    hd = (~una.abstained_b).astype(float) - (~una.abstained_a).astype(float)
    hall_ci = stats.bootstrap_mean_ci(hd, una.article_a) if len(una) else (np.nan, np.nan)
    if ci[0] > 0:
        verdict = "better"
    elif ci[1] < -margin:
        verdict = "worse"
    elif ci[0] > -margin:
        verdict = "non-inferior"
    else:
        verdict = "inconclusive"
    return {"diff": diff, "ci": ci, "naive_ci": naive,
            "ci_width_ratio": (ci[1] - ci[0]) / max(naive[1] - naive[0], 1e-9),
            **mc, "p_discordant": p_disc,
            "items_for_mde": stats.mcnemar_sample_size(p_disc, mde),
            "hall_diff": hd.mean() if len(una) else np.nan, "hall_ci": hall_ci, "verdict": verdict}
