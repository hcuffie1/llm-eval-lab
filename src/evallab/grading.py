"""Grading: cheap deterministic checks first, an LLM judge only where they can't decide.

Routing rule for one answer:
  - unanswerable question: correct if and only if the system abstained
  - answerable question, system abstained: incorrect
  - answerable question, exact match with a reference: correct
  - anything else (a paraphrase, extra words, a different answer): the judge decides

Exact match can only produce false negatives ("1,991 metres" vs "1991 m"),
never false positives, so trusting it when it says yes is safe. That keeps
the judge to the minority of answers that need judgment, which cuts cost and
means the judge is calibrated on exactly the cases it actually grades.
"""
from __future__ import annotations

import collections
import json
import re
import string

ABSTAIN_TOKEN = "UNANSWERABLE"


def normalize(s: str) -> str:
    """The official SQuAD normalization: lowercase, strip punctuation, articles and extra spaces."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds: list[str]) -> bool:
    return any(normalize(pred) == normalize(g) for g in golds)


def f1(pred: str, golds: list[str]) -> float:
    def one(p, g):
        pt, gt = normalize(p).split(), normalize(g).split()
        common = collections.Counter(pt) & collections.Counter(gt)
        same = sum(common.values())
        if not pt or not gt:
            return float(pt == gt)
        if same == 0:
            return 0.0
        prec, rec = same / len(pt), same / len(gt)
        return 2 * prec * rec / (prec + rec)
    return max((one(pred, g) for g in golds), default=0.0)


def is_abstain(pred: str) -> bool:
    p = pred.strip()
    return p == "" or ABSTAIN_TOKEN.lower() in p.lower()


JUDGE_SYSTEM = (
    "You grade answers to reading-comprehension questions. You are given the question, one or more "
    "reference answers written by people, and a candidate answer. Decide whether the candidate gives the "
    "same answer as at least one reference.\n\n"
    "Correct: names the same entity, number, date or fact as a reference, even if worded differently, "
    "abbreviated, or with extra words that do not change the meaning.\n"
    "Incorrect: a different entity or value, only part of a multi-part answer, a hedge between options, "
    "or extra claims that contradict the references.\n\n"
    "Judge only against the references. Do not use outside knowledge to decide what is true."
)

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "description": "One or two sentences comparing candidate and references."},
        "verdict": {"type": "string", "enum": ["correct", "incorrect"]},
    },
    "required": ["reasoning", "verdict"],
    "additionalProperties": False,
}


def judge_prompt(question: str, golds: list[str], answer: str) -> str:
    refs = "\n".join(f"- {g}" for g in golds)
    return f"Question: {question}\n\nReference answers:\n{refs}\n\nCandidate answer: {answer}"


def parse_judge(text: str) -> tuple[str, str]:
    try:
        obj = json.loads(text)
        v = obj.get("verdict", "").strip().lower()
        if v in {"correct", "incorrect"}:
            return v, obj.get("reasoning", "")
    except (json.JSONDecodeError, AttributeError):
        pass
    low = text.lower()
    if "incorrect" in low:
        return "incorrect", text
    if "correct" in low:
        return "correct", text
    return "incorrect", "unparseable judge output: " + text[:200]


def route(answerable: bool, pred: str, golds: list[str]) -> dict:
    """Deterministic grade, or a flag that the judge is needed."""
    abst = is_abstain(pred)
    out = {"abstained": abst, "em": False, "f1": 0.0, "needs_judge": False, "correct": None}
    if not answerable:
        out["correct"] = abst
        return out
    if abst:
        out["correct"] = False
        return out
    out["em"] = exact_match(pred, golds)
    out["f1"] = f1(pred, golds)
    if out["em"]:
        out["correct"] = True
    else:
        out["needs_judge"] = True
    return out
