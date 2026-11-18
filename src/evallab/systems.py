"""A RAG system = a retriever depth + a prompt + a model. Running one over the eval set."""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .data import Doc, Item
from .grading import ABSTAIN_TOKEN, JUDGE_SCHEMA, JUDGE_SYSTEM, judge_prompt, parse_judge, route
from .retrieval import BM25

PROMPTS = {
    # The production-style prompt: answer from the passages, or say you can't.
    "grounded": (
        "Answer the question using only the numbered passages. Reply with the shortest phrase that answers it, "
        "copied from a passage when possible, and nothing else. If the passages do not contain the answer, "
        f"reply exactly {ABSTAIN_TOKEN}."
    ),
    # The ablation: same task with no permission to abstain. Shows what the abstain instruction buys.
    "no_abstain": (
        "Answer the question using the numbered passages. Reply with the shortest phrase that answers it, "
        "and nothing else."
    ),
}


@dataclass
class SystemSpec:
    name: str
    model: str
    k: int = 3
    prompt: str = "grounded"
    effort: str | None = "low"


def user_prompt(question: str, passages: list[str]) -> str:
    body = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    return f"Passages:\n\n{body}\n\nQuestion: {question}"


class Runner:
    def __init__(self, docs: list[Doc], provider, judge_model: str, workers: int = 8):
        self.docs = docs
        self.pid_index = {d.pid: i for i, d in enumerate(docs)}
        self.bm25 = BM25([d.text for d in docs])
        self.provider = provider
        self.judge_model = judge_model
        self.workers = workers
        self._rank_cache: dict[str, list[int]] = {}

    def ranked(self, item: Item, k: int = 10) -> list[int]:
        if item.qid not in self._rank_cache:
            self._rank_cache[item.qid] = self.bm25.top_k(item.question, max(k, 10))
        return self._rank_cache[item.qid][:k]

    def answer_one(self, spec: SystemSpec, item: Item, repeat: int = 0) -> dict:
        top = self.ranked(item, spec.k)
        gold_idx = self.pid_index[item.gold_pid]
        passages = [self.docs[i].text for i in top]
        hint = {"system": spec.name, "qid": item.qid, "article": item.article, "answerable": item.answerable, "golds": item.answers,
                "plausible": item.plausible, "retrieved_gold": gold_idx in top,
                "allow_abstain": spec.prompt == "grounded",
                "context_words": [w for w in re.findall(r"[A-Za-z][a-z]{3,}", " ".join(passages))][:200] or ["none"]}
        r = self.provider.complete(PROMPTS[spec.prompt], user_prompt(item.question, passages), model=spec.model,
                                   effort=spec.effort, repeat=repeat, max_tokens=2000, hint=hint)
        g = route(item.answerable, r.text, item.answers)
        row = {"system": spec.name, "model": spec.model, "qid": item.qid, "article": item.article,
               "answerable": item.answerable, "question": item.question, "references": item.answers,
               "answer": r.text, "retrieved": [self.docs[i].pid for i in top],
               "retrieved_gold": gold_idx in top, "repeat": repeat, "latency_s": round(r.latency_s, 3),
               "input_tokens": r.input_tokens, "output_tokens": r.output_tokens, "cost_usd": r.cost_usd,
               **g, "judge_verdict": None, "judge_reason": None, "judge_cost_usd": 0.0}
        if "sim_correct" in r.meta:
            row["sim_correct"] = r.meta["sim_correct"]
        if g["needs_judge"]:
            jh = {"role": "judge", "system": spec.name, "qid": item.qid, "sim_correct": r.meta.get("sim_correct")}
            jr = self.provider.complete(JUDGE_SYSTEM, judge_prompt(item.question, item.answers, r.text),
                                        model=self.judge_model, effort="medium", repeat=0,
                                        json_schema=JUDGE_SCHEMA, max_tokens=3000, hint=jh)
            verdict, reason = parse_judge(jr.text)
            row.update(judge_verdict=verdict, judge_reason=reason, correct=verdict == "correct",
                       judge_cost_usd=jr.cost_usd)
        return row

    def run(self, spec: SystemSpec, items: list[Item], repeat: int = 0, progress=None) -> list[dict]:
        with ThreadPoolExecutor(self.workers) as ex:
            futures = [ex.submit(self.answer_one, spec, it, repeat) for it in items]
            rows = []
            for i, f in enumerate(futures):
                rows.append(f.result())
                if progress and (i + 1) % 50 == 0:
                    progress(f"  {spec.name} repeat {repeat}: {i + 1}/{len(items)}")
        return rows
