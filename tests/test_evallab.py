"""Each piece is checked against a case where the right answer is known."""
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evallab import grading, stats  # noqa: E402
from evallab.data import parse_squad, sample_items, toy_squad  # noqa: E402
from evallab.retrieval import BM25, mrr, recall_at_k  # noqa: E402


# ---------- grading ----------

def test_squad_normalization_and_exact_match():
    assert grading.exact_match("The Mediterranean Sea.", ["the Mediterranean Sea"])
    assert not grading.exact_match("Mediterranean", ["the Mediterranean Sea"])
    assert grading.f1("Mediterranean", ["the Mediterranean Sea"]) == 2 * (1 * 0.5) / 1.5


def test_routing_sends_only_ambiguous_answers_to_the_judge():
    assert grading.route(False, "UNANSWERABLE", [])["correct"] is True
    assert grading.route(False, "Paris", [])["correct"] is False
    assert grading.route(True, "UNANSWERABLE", ["Paris"])["correct"] is False
    assert grading.route(True, "paris", ["Paris"])["correct"] is True
    r = grading.route(True, "It was Paris.", ["Paris"])
    assert r["needs_judge"] and r["correct"] is None


def test_judge_output_parsing():
    assert grading.parse_judge('{"reasoning": "same city", "verdict": "correct"}')[0] == "correct"
    assert grading.parse_judge("Verdict: incorrect")[0] == "incorrect"
    assert grading.parse_judge("???")[0] == "incorrect"


# ---------- retrieval ----------

def test_bm25_finds_the_source_paragraph():
    docs, items = parse_squad(toy_squad())
    bm = BM25([d.text for d in docs])
    idx = {d.pid: i for i, d in enumerate(docs)}
    ans = [i for i in items if i.answerable]
    ranked = [bm.top_k(i.question, 3) for i in ans]
    gold = [idx[i.gold_pid] for i in ans]
    assert recall_at_k(ranked, gold, 1) >= 0.8
    assert mrr(ranked, gold) >= 0.85


def test_sampling_is_reproducible_and_balanced():
    _, items = parse_squad(toy_squad())
    a = sample_items(items, 12, 0.5, seed=3)
    b = sample_items(items, 12, 0.5, seed=3)
    assert [i.qid for i in a] == [i.qid for i in b]
    assert sum(i.answerable for i in a) == 6


# ---------- statistics ----------

def test_mcnemar_holds_its_false_positive_rate():
    rng = np.random.default_rng(0)
    rejections = 0
    for _ in range(2000):
        p = rng.uniform(0.3, 0.9, 300)            # item difficulty shared by both systems
        a, b = rng.random(300) < p, rng.random(300) < p
        rejections += stats.mcnemar(a, b)["p_value"] < 0.05
    assert rejections / 2000 <= 0.06


def test_mcnemar_sample_size_delivers_the_promised_power():
    rng = np.random.default_rng(1)
    p_disc, delta = 0.20, 0.05
    n = stats.mcnemar_sample_size(p_disc, delta)
    hits = 0
    for _ in range(1000):
        u = rng.random(n)
        b_wins = u < (p_disc + delta) / 2
        a_wins = (u >= (p_disc + delta) / 2) & (u < p_disc)
        a = a_wins.copy()
        b = b_wins.copy()
        hits += stats.mcnemar(a, b)["p_value"] < 0.05
    assert 0.74 <= hits / 1000 <= 0.88


def test_cluster_bootstrap_covers_when_naive_does_not():
    rng = np.random.default_rng(2)
    cover_c = cover_n = 0
    for _ in range(300):
        clusters = np.repeat(np.arange(30), 10)
        article = rng.normal(0, 1.2, 30)[clusters]
        p = 1 / (1 + np.exp(-(0.4 + article)))
        y = (rng.random(300) < p).astype(float)
        truth = np.mean(1 / (1 + np.exp(-(0.4 + rng.normal(0, 1.2, 200000)))))
        lo, hi = stats.bootstrap_mean_ci(y, clusters, n_boot=400, seed=1)
        cover_c += lo <= truth <= hi
        lo, hi = stats.bootstrap_mean_ci(y, n_boot=400, seed=1)
        cover_n += lo <= truth <= hi
    assert cover_c / 300 >= 0.88
    assert cover_n / 300 < cover_c / 300 - 0.1


def test_rogan_gladen_removes_judge_bias():
    rng = np.random.default_rng(3)
    true_acc, se, sp, n = 0.40, 0.95, 0.75, 4000   # a lenient judge
    truth = rng.random(n) < true_acc
    judge = np.where(truth, rng.random(n) < se, rng.random(n) > sp)
    calib = rng.choice(n, 300, replace=False)
    r = stats.corrected_accuracy(np.zeros(n, bool), np.ones(n, bool), judge, truth[calib], judge[calib], n_boot=300)
    assert r["raw"] - true_acc > 0.08                # the raw judge rate is inflated
    assert abs(r["corrected"] - true_acc) < 0.03      # the correction recovers the truth
    assert r["ci"][0] <= true_acc <= r["ci"][1]


def test_kappa_and_judge_rates():
    h = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
    j = np.array([1, 1, 1, 0, 0, 0, 0, 1], bool)
    r = stats.judge_error_rates(h, j)
    assert r["sensitivity"] == 0.75 and r["specificity"] == 0.75
    assert abs(r["kappa"] - 0.5) < 1e-9


def test_repeat_variance_separates_item_and_call_noise():
    rng = np.random.default_rng(4)
    p = rng.beta(0.5, 0.5, 400)                        # items are mostly easy or mostly hard
    m = (rng.random((400, 8)) < p[:, None]).astype(float)
    rv = stats.repeat_variance(m)
    true_between = p.var()
    assert abs(rv["between_item_var"] - true_between) < 0.02
    assert rv["icc"] > 0.4


# ---------- end to end ----------

def test_pipeline_runs_offline_on_the_toy_set():
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_eval.py"), "--toy"],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    text = open(os.path.join(ROOT, "reports", "toy", "RESULTS.md")).read()
    for section in ["Retrieval", "Systems", "Where the misses come from", "better than", "judge", "Run-to-run"]:
        assert section in text
