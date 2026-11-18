"""The statistics that decide whether one system is really better than another.

Eval results are small samples with structure: every system answers the
SAME questions (paired), questions about the same article are correlated
(clustered), the same prompt can give different answers on different calls
(repeat noise), and the LLM judge itself makes mistakes (measurement error).
Each function here handles one of those.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Interval for a proportion that behaves well near 0 and 1 and at small n."""
    if n == 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half, mid + half)


def bootstrap_mean_ci(values, clusters=None, n_boot: int = 2000, alpha: float = 0.05,
                      seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap for a mean. With `clusters`, whole clusters are resampled.

    Resampling questions one at a time treats them as independent. Questions
    about the same article share difficulty, so the effective sample is
    smaller than the item count and the naive interval is too narrow.
    Resampling articles keeps that correlation inside each draw.
    """
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    if clusters is None:
        idx = rng.integers(0, len(v), size=(n_boot, len(v)))
        means = v[idx].mean(axis=1)
    else:
        c = np.asarray(clusters)
        uniq, inv = np.unique(c, return_inverse=True)
        sums = np.bincount(inv, weights=v)
        counts = np.bincount(inv).astype(float)
        draw = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
        means = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def mcnemar(correct_a, correct_b) -> dict:
    """Exact McNemar test for two systems graded on the same items.

    Only the discordant items carry information about which system is better:
    b = items A got right and B got wrong, c = the reverse. Under no
    difference, each discordant item is a coin flip.
    """
    a, b_ = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    b = int((a & ~b_).sum())
    c = int((~a & b_).sum())
    n = b + c
    p = 1.0 if n == 0 else float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))
    return {"a_only": b, "b_only": c, "discordant": n, "p_value": p}


def mcnemar_sample_size(p_discordant: float, delta: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Items needed to detect an accuracy difference `delta` with a paired test (Connor, 1987).

    p_discordant is the share of items where the two systems disagree. Two
    systems that disagree often need more items to separate, even at the same
    accuracy gap.
    """
    if delta <= 0 or p_discordant <= delta ** 2:
        return int(1e9)
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    n = (za * np.sqrt(p_discordant) + zb * np.sqrt(p_discordant - delta ** 2)) ** 2 / delta ** 2
    return int(np.ceil(n))


def cohens_kappa(x, y) -> float:
    """Agreement between two raters beyond what chance would give."""
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    po = (x == y).mean()
    pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def judge_error_rates(human, judge) -> dict:
    """Sensitivity and specificity of the judge, taking human labels as truth."""
    h, j = np.asarray(human, bool), np.asarray(judge, bool)
    se = (j & h).sum() / max(h.sum(), 1)
    sp = (~j & ~h).sum() / max((~h).sum(), 1)
    return {"n": int(len(h)), "agreement": float((h == j).mean()), "kappa": cohens_kappa(h, j),
            "sensitivity": float(se), "specificity": float(sp)}


def rogan_gladen(observed_rate: float, se: float, sp: float) -> float:
    """Correct an observed 'correct' rate for a judge with known sensitivity and specificity.

    observed = true * se + (1 - true) * (1 - sp), solved for true. A judge
    that says yes too easily inflates accuracy; this removes that inflation.
    """
    denom = se + sp - 1
    if denom <= 0:
        return float("nan")
    return float(np.clip((observed_rate + sp - 1) / denom, 0, 1))


def corrected_accuracy(det_correct, judged, judge_says_correct, calib_human, calib_judge,
                       n_boot: int = 2000, seed: int = 0) -> dict:
    """Accuracy where judge-graded items are corrected for judge error, with a bootstrap interval.

    det_correct: per-item correctness for deterministically graded items (ignored where judged).
    judged: mask of items the judge graded. Both the eval items and the
    calibration sample are resampled, so the interval includes uncertainty
    about the judge's own error rates.
    """
    det = np.asarray(det_correct, bool)
    jm = np.asarray(judged, bool)
    jv = np.asarray(judge_says_correct, bool)
    ch, cj = np.asarray(calib_human, bool), np.asarray(calib_judge, bool)
    n = len(det)

    def est(det_s, jm_s, jv_s, ch_s, cj_s):
        r = judge_error_rates(ch_s, cj_s)
        k = jm_s.sum()
        fixed = (det_s & ~jm_s).sum()
        if k == 0:
            return fixed / len(det_s)
        q = jv_s[jm_s].mean()
        return (fixed + k * rogan_gladen(q, r["sensitivity"], r["specificity"])) / len(det_s)

    point = est(det, jm, jv, ch, cj)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        c = rng.integers(0, len(ch), len(ch))
        boots.append(est(det[i], jm[i], jv[i], ch[c], cj[c]))
    raw = ((det & ~jm) | (jm & jv)).mean()
    return {"raw": float(raw), "corrected": float(point),
            "ci": (float(np.nanquantile(boots, 0.025)), float(np.nanquantile(boots, 0.975)))}


def repeat_variance(correct_matrix) -> dict:
    """Split run-to-run noise from question-to-question differences.

    correct_matrix: items x repeats, 1 if that call was graded correct. The
    variance of the overall accuracy is about between/n + within/(n*R), so
    when `between` dominates, more questions help far more than more repeats.
    """
    m = np.asarray(correct_matrix, float)
    n, r = m.shape
    item_means = m.mean(axis=1)
    within = m.var(axis=1, ddof=1).mean() if r > 1 else 0.0
    between = max(item_means.var(ddof=1) - within / r, 0.0)
    flips = float(((m.min(axis=1) == 0) & (m.max(axis=1) == 1)).mean())
    return {"items": n, "repeats": r, "between_item_var": float(between), "within_item_var": float(within),
            "share_of_items_that_flip": flips,
            "icc": float(between / (between + within)) if between + within > 0 else float("nan"),
            "accuracy_by_repeat": m.mean(axis=0).tolist()}
