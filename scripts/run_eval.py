"""Run the eval and write the report.

    python scripts/run_eval.py --simulate      # offline: real questions, simulated systems with known quality
    python scripts/run_eval.py                 # live: prints an estimated cost and stops
    python scripts/run_eval.py --yes           # live: runs it (needs ANTHROPIC_API_KEY)
    python scripts/run_eval.py --report-only   # recompute every statistic from saved runs, no API calls

Live answers are cached in data/cache and saved to runs/live/, so reruns are free.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from evallab import analysis, figures, stats  # noqa: E402
from evallab.data import load_squad, parse_squad, sample_items, toy_squad  # noqa: E402
from evallab.providers import DEFAULT_PRICES, SimSkill, SimulatedProvider  # noqa: E402
from evallab.retrieval import mrr, recall_at_k  # noqa: E402
from evallab.systems import PROMPTS, Runner, SystemSpec, user_prompt  # noqa: E402


def pct(x, d=1):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}%"


def pp(x, d=1):
    return f"{100 * x:+.{d}f} pp"


def p_fmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def md_table(rows: list[dict]) -> str:
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=lambda o: bool(o) if isinstance(o, np.bool_) else str(o)) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def estimate_cost(cfg, runner, items, specs) -> float:
    total = 0.0
    n_rep = cfg["repeats"]["n_items"] * (cfg["repeats"]["n_repeats"] - 1)
    for s in specs:
        toks_in = np.mean([len(PROMPTS[s.prompt] + user_prompt(it.question, [runner.docs[i].text for i in runner.ranked(it, s.k)])) / 4
                           for it in items[:60]])
        calls = len(items) + (n_rep if s.name == cfg["repeats"]["system"] else 0)
        p = DEFAULT_PRICES[s.model]
        total += calls * (toks_in * p["input"] + 150 * p["output"]) / 1e6   # output includes some thinking
        jp = DEFAULT_PRICES[cfg["judge"]["model"]]
        total += 0.25 * calls * (350 * jp["input"] + 400 * jp["output"]) / 1e6
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "default.json"))
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--toy", action="store_true", help="tiny built-in dataset (tests)")
    ap.add_argument("--yes", action="store_true", help="confirm live API spend")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="use fewer items (smoke test)")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    mode = "simulated" if args.simulate or args.toy else "live"
    run_dir = os.path.join(ROOT, "runs", "toy" if args.toy else mode)
    rep_dir = os.path.join(ROOT, "reports", "toy" if args.toy else mode)
    os.makedirs(os.path.join(rep_dir, "figures"), exist_ok=True)

    docs, all_items = parse_squad(toy_squad()) if args.toy else load_squad(os.path.join(ROOT, "data", "dev-v2.0.json"))
    n = min(args.limit or cfg["dataset"]["n_items"], len(all_items))
    items = sample_items(all_items, n, cfg["dataset"]["answerable_share"], cfg["dataset"]["seed"])
    specs = [SystemSpec(**s) for s in cfg["systems"]]
    rep_cfg = cfg["repeats"]

    if mode == "simulated":
        provider = SimulatedProvider({k: SimSkill(**v) for k, v in cfg["simulate"].items()}, seed=1)
    else:
        provider = None
    runner = Runner(docs, provider, cfg["judge"]["model"], workers=cfg.get("workers", 8))

    answers_path = os.path.join(run_dir, "answers.jsonl")
    repeats_path = os.path.join(run_dir, "repeats.jsonl")
    if not args.report_only:
        if mode == "live":
            est = estimate_cost(cfg, runner, items, specs)
            print(f"Estimated live cost: about ${est:.2f} for {len(items)} questions x {len(specs)} systems, "
                  f"{rep_cfg['n_repeats']} repeats on {rep_cfg['n_items']}, judge {cfg['judge']['model']}.")
            if not args.yes:
                print("Rerun with --yes to spend it. Nothing was called.")
                return
            from evallab.providers import AnthropicProvider
            runner.provider = AnthropicProvider(cache_dir=os.path.join(ROOT, "data", "cache"))
        rows = []
        for s in specs:
            rows += runner.run(s, items, 0, progress=print)
        write_jsonl(answers_path, rows)
        rep_spec = next(s for s in specs if s.name == rep_cfg["system"])
        rep_items = items[: rep_cfg["n_items"]]
        rep_rows = [r for r in rows if r["system"] == rep_spec.name and r["qid"] in {i.qid for i in rep_items}]
        for k in range(1, rep_cfg["n_repeats"]):
            rep_rows += runner.run(rep_spec, rep_items, k, progress=print)
        write_jsonl(repeats_path, rep_rows)
        if mode == "simulated":
            make_simulated_labels(rows, cfg, os.path.join(run_dir, "simulated_human_labels.csv"))

    rows = read_jsonl(answers_path)
    df = pd.DataFrame(rows)
    report(cfg, mode, df, pd.DataFrame(read_jsonl(repeats_path)), runner, items, run_dir, rep_dir, args)


def make_simulated_labels(rows, cfg, path):
    """Stand-in for human labels in the offline demo: the simulator knows the truth."""
    judged = [r for r in rows if r["needs_judge"]]
    rng = np.random.default_rng(cfg["calibration"]["seed"])
    pick = rng.choice(len(judged), min(cfg["calibration"]["n_labels"], len(judged)), replace=False)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "qid", "human_correct"])
        for i in pick:
            w.writerow([judged[i]["system"], judged[i]["qid"], int(judged[i]["sim_correct"])])


def load_labels(mode, run_dir):
    path = os.path.join(ROOT, "labels", "human_labels.csv") if mode == "live" else \
        os.path.join(run_dir, "simulated_human_labels.csv")
    if not os.path.exists(path):
        return None, path
    lab = pd.read_csv(path)
    return (lab if len(lab) else None), path


def report(cfg, mode, df, rep, runner, items, run_dir, rep_dir, args):
    base_name = cfg["baseline"]
    source = ("LIVE run on the Claude API" if mode == "live" else
              "SIMULATED systems with known quality on real SQuAD 2.0 questions (`--simulate`)")
    if args.toy:
        source = "toy dataset (tests)"
    out = [f"# Results\n\nData: {source}. {len(items)} questions "
           f"({sum(i.answerable for i in items)} answerable, {sum(not i.answerable for i in items)} unanswerable) "
           f"from {len({i.article for i in items})} Wikipedia articles, answered over a corpus of "
           f"{len(runner.docs):,} paragraphs. Judge: `{cfg['judge']['model']}`.\n"]

    # Retrieval
    ans_items = [i for i in items if i.answerable]
    ranked = [runner.ranked(i, 10) for i in ans_items]
    gold = [runner.pid_index[i.gold_pid] for i in ans_items]
    out.append("## 1. Retrieval (BM25, answerable questions)\n")
    out.append(md_table([{"recall@1": pct(recall_at_k(ranked, gold, 1)), "recall@3": pct(recall_at_k(ranked, gold, 3)),
                          "recall@5": pct(recall_at_k(ranked, gold, 5)), "recall@10": pct(recall_at_k(ranked, gold, 10)),
                          "MRR": f"{mrr(ranked, gold):.3f}"}]) + "\n")
    out.append("SQuAD questions were written by people looking at the paragraph, so they share a lot of words with it. "
               "That makes lexical retrieval easier here than on real enterprise documents.\n")

    # Systems
    out.append("## 2. Systems\n")
    sums, plot_rows, sys_rows = {}, [], []
    for s in cfg["systems"]:
        d = df[df.system == s["name"]]
        m = analysis.summarize(d)
        sums[s["name"]] = m
        plot_rows.append({"name": s["name"], "acc": m["accuracy"], "acc_lo": m["accuracy_ci"][0],
                          "acc_hi": m["accuracy_ci"][1], "hall": m["hallucination_rate"],
                          "hall_lo": m["hallucination_ci"][0], "hall_hi": m["hallucination_ci"][1]})
        sys_rows.append({"system": s["name"], "model": s["model"], "k": s["k"], "prompt": s["prompt"],
                         "accuracy [95% CI]": f"{pct(m['accuracy'])} [{pct(m['accuracy_ci'][0], 0)}, {pct(m['accuracy_ci'][1], 0)}]",
                         "answerable acc.": pct(m["answerable_accuracy"]), "EM": pct(m["exact_match_answerable"]),
                         "F1": pct(m["f1_answerable"]), "hallucination": pct(m["hallucination_rate"]),
                         "false abstain": pct(m["false_abstain_rate"]), "sent to judge": pct(m["judged_share"]),
                         "$ per 1k Qs": f"{m['cost_per_1000']:.2f}", "p50 latency": f"{m['latency_p50']:.2f}s"})
    out.append(md_table(sys_rows) + "\n")
    out.append("Accuracy counts an abstention as correct only on unanswerable questions. Hallucination = answered a "
               "question whose answer is not in the corpus. Intervals resample whole articles. EM and F1 are the "
               "standard SQuAD string metrics on answerable questions, shown to compare with the judge-based accuracy.\n")
    figures.systems_plot(plot_rows, base_name, os.path.join(rep_dir, "figures", "systems.png"))
    out.append("![Systems](figures/systems.png)\n")

    # Error attribution
    out.append("## 3. Where the misses come from (answerable questions)\n")
    out.append(md_table([{"system": k, **{c: pct(v) for c, v in analysis.error_attribution(df[df.system == k]).items()}}
                         for k in sums]) + "\n")
    out.append("A generation miss had the right paragraph in its context and still answered wrong. A retrieval miss "
               "never saw it. The fix for each is different: a better model or prompt, or a better retriever.\n")

    # Comparisons
    out.append(f"## 4. Is each change better than `{base_name}`?\n")
    base = df[df.system == base_name]
    comp_rows, comps = [], {}
    for s in cfg["systems"]:
        if s["name"] == base_name:
            continue
        c = analysis.compare(base, df[df.system == s["name"]], cfg["gate"]["accuracy_margin"],
                             cfg["gate"]["min_detectable_difference"])
        comps[s["name"]] = c
        comp_rows.append({"candidate": s["name"], "accuracy change": pp(c["diff"]),
                          "95% CI (clustered)": f"[{pp(c['ci'][0])}, {pp(c['ci'][1])}]",
                          "clustered / naive CI width": f"{c['ci_width_ratio']:.2f}",
                          "McNemar p": p_fmt(c["p_value"]), "wins / losses": f"{c['b_only']} / {c['a_only']}",
                          "hallucination change": pp(c["hall_diff"]),
                          f"items to detect {100 * cfg['gate']['min_detectable_difference']:.0f} pp": f"{c['items_for_mde']:,}",
                          "verdict": c["verdict"]})
    out.append(md_table(comp_rows) + "\n")
    out.append(f"Verdict rule: **better** if the whole interval is above 0; **non-inferior** if it stays above "
               f"-{100 * cfg['gate']['accuracy_margin']:.0f} pp; **worse** if it is entirely below that; otherwise "
               "**inconclusive**. Wins and losses are the discordant questions McNemar uses: only questions where the "
               "two systems disagree say anything about which is better. The last numeric column is how many questions "
               "a rerun would need for 80% power, given how often the pair disagrees.\n")

    # Judge calibration
    out.append("## 5. Can the judge be trusted?\n")
    labels, lpath = load_labels(mode, run_dir)
    judged = df[df.needs_judge]
    out.append(f"{pct(len(judged) / len(df))} of answers went to the judge; the rest were graded by exact match "
               "or abstention rules.\n")
    corr_rows = []
    if labels is None:
        out.append(f"No human labels yet. Run `python scripts/label.py` to label {cfg['calibration']['n_labels']} "
                   f"judged answers blind (saved to `{os.path.relpath(lpath, ROOT)}`), then `--report-only`.\n")
    else:
        lab = labels.merge(judged[["system", "qid", "judge_verdict"]], on=["system", "qid"])
        h, j = lab.human_correct.astype(bool).to_numpy(), (lab.judge_verdict == "correct").to_numpy()
        er = stats.judge_error_rates(h, j)
        who = "simulated human labels (the simulator's truth)" if mode != "live" else "hand labels"
        out.append(f"Against {er['n']} {who}: agreement {pct(er['agreement'])}, Cohen's kappa {er['kappa']:.2f}, "
                   f"sensitivity {pct(er['sensitivity'])} (says correct when it is), specificity "
                   f"{pct(er['specificity'])} (says incorrect when it is).\n")
        for name in sums:
            d = df[df.system == name]
            det = d.correct.astype(bool) & ~d.needs_judge
            r = stats.corrected_accuracy(det.to_numpy(), d.needs_judge.to_numpy(),
                                         (d.judge_verdict == "correct").to_numpy(), h, j, n_boot=1000)
            row = {"system": name, "accuracy as judged": pct(r["raw"]), "corrected for judge error": pct(r["corrected"]),
                   "95% CI": f"[{pct(r['ci'][0], 0)}, {pct(r['ci'][1], 0)}]"}
            if "sim_correct" in d and d["sim_correct"].notna().all():
                row["true (simulator)"] = pct(d.sim_correct.astype(bool).mean())
            corr_rows.append(row)
        out.append(md_table(corr_rows) + "\n")
        out.append("The correction (Rogan-Gladen) solves for the accuracy that, passed through a judge with these "
                   "error rates, would produce what we observed. Its interval resamples the labels too, so it carries "
                   "the uncertainty about the judge.\n")

    # Repeats
    out.append(f"## 6. Run-to-run variation (`{cfg['repeats']['system']}`)\n")
    if len(rep):
        mat = rep.pivot_table(index="qid", columns="repeat", values="correct", aggfunc="first").dropna().astype(float)
        rv = stats.repeat_variance(mat.to_numpy())
        out.append(f"{rv['items']} questions asked {rv['repeats']} times each. Accuracy by repeat: "
                   f"{', '.join(pct(a, 1) for a in rv['accuracy_by_repeat'])}. {pct(rv['share_of_items_that_flip'])} of "
                   f"questions were graded right on some calls and wrong on others. Between-question variance "
                   f"{rv['between_item_var']:.3f} vs within-question {rv['within_item_var']:.3f} (ICC {rv['icc']:.2f}).\n")
        out.append("Current Claude models don't take a temperature setting, so the same prompt can give different answers "
                   "on different calls. When most variance sits between questions, adding questions narrows the "
                   "interval far more than repeating the same ones.\n")
        vr = rv

    with open(os.path.join(rep_dir, "RESULTS.md"), "w") as f:
        f.write("\n".join(out))
    print("\n".join(out[:3]))

    if args.toy:
        return
    b = sums[base_name]
    lines = [f"_Last run on: {source}._\n"]
    cost_txt = f", ${b['cost_per_1000']:.2f} per 1,000 questions" if mode == "live" else ""
    lines.append(f"- Baseline `{base_name}`: {pct(b['accuracy'])} accuracy, {pct(b['hallucination_rate'])} hallucination "
                 f"on unanswerable questions{cost_txt}.")
    for k, c in comps.items():
        lines.append(f"- `{k}`: accuracy {pp(c['diff'])} [{pp(c['ci'][0])}, {pp(c['ci'][1])}], hallucination "
                     f"{pp(c['hall_diff'])}, verdict **{c['verdict']}**.")
    if corr_rows:
        lines.append(f"- Judge vs {'hand' if mode == 'live' else 'simulated human'} labels: kappa {er['kappa']:.2f}; correcting for judge error moves baseline accuracy "
                     f"from {corr_rows[0]['accuracy as judged']} to {corr_rows[0]['corrected for judge error']}.")
    if len(rep):
        lines.append(f"- Repeating the same {vr['items']} questions {vr['repeats']} times: {pct(vr['share_of_items_that_flip'])} "
                     f"of questions flip between right and wrong.")
    headline = "\n".join(lines) + "\n"
    readme = os.path.join(ROOT, "README.md")
    if os.path.exists(readme):
        text = open(readme).read()
        a, z = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
        current = text.split(a)[1].split(z)[0] if a in text else ""
        if a in text and (mode == "live" or "LIVE run" not in current):
            text = text.split(a)[0] + a + "\n" + headline + z + text.split(z)[1]
            open(readme, "w").write(text)
    print(headline)


if __name__ == "__main__":
    main()
