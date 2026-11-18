"""Model providers: the Anthropic API, and a simulator with known quality.

Every live call is cached on disk, keyed by everything that affects the
output (model, prompts, effort, schema, repeat number). Re-running a report
costs nothing, and the committed run files let anyone recompute every
statistic without an API key.

The simulator exists for the same reason as in incrementality-lab: the
statistics have to recover a known answer before they are trusted on real
model output. It produces answers with a set accuracy, abstention rate and
paraphrase rate, so the whole pipeline (grading, judge calibration,
comparisons, power) can be checked end to end offline.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass

import numpy as np

from .grading import ABSTAIN_TOKEN

DEFAULT_PRICES = {  # USD per million tokens, base rates (Claude API pricing page, Nov 2026)
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00},
    "claude-opus-5-5": {"input": 4.00, "output": 20.00},
}


@dataclass
class Response:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cost_usd: float
    cached: bool
    meta: dict


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:32]


class AnthropicProvider:
    def __init__(self, cache_dir: str = os.path.join("data", "cache"), prices: dict | None = None,
                 max_retries: int = 8):
        import anthropic  # imported here so the offline demo and tests don't need the SDK

        self.client = anthropic.Anthropic(max_retries=max_retries)
        self.cache_dir = cache_dir
        self.prices = prices or DEFAULT_PRICES
        os.makedirs(cache_dir, exist_ok=True)

    def cost(self, model: str, tin: int, tout: int) -> float:
        p = self.prices.get(model, {"input": 0.0, "output": 0.0})
        return (tin * p["input"] + tout * p["output"]) / 1e6

    def complete(self, system: str, user: str, *, model: str, effort: str | None = None, repeat: int = 0,
                 json_schema: dict | None = None, max_tokens: int = 300, hint: dict | None = None) -> Response:
        key = _key(model, system, user, effort, json_schema, repeat, max_tokens)
        path = os.path.join(self.cache_dir, key + ".json")
        if os.path.exists(path):
            with open(path) as f:
                d = json.load(f)
            return Response(d["text"], d["input_tokens"], d["output_tokens"], d["latency_s"],
                            self.cost(model, d["input_tokens"], d["output_tokens"]), True, {})
        kwargs = {"model": model, "max_tokens": max_tokens, "system": system,
                  "messages": [{"role": "user", "content": user}]}
        output_config = {}
        if effort:
            output_config["effort"] = effort
        if json_schema:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        if output_config:
            kwargs["output_config"] = output_config
        t0 = time.time()
        msg = self.client.messages.create(**kwargs)
        text = "".join(getattr(b, "text", "") for b in msg.content).strip()
        tin, tout = msg.usage.input_tokens, msg.usage.output_tokens
        if not text and msg.stop_reason == "max_tokens":
            # Thinking counts toward max_tokens; an empty reply here is a truncation, not an abstention.
            kwargs["max_tokens"] = 4 * max_tokens
            msg = self.client.messages.create(**kwargs)
            text = "".join(getattr(b, "text", "") for b in msg.content).strip()
            tin, tout = tin + msg.usage.input_tokens, tout + msg.usage.output_tokens
        latency = time.time() - t0
        with open(path + ".tmp", "w") as f:
            json.dump({"text": text, "input_tokens": tin, "output_tokens": tout, "latency_s": latency,
                       "model": model}, f)
        os.replace(path + ".tmp", path)
        return Response(text, tin, tout, latency, self.cost(model, tin, tout), False, {})


@dataclass
class SimSkill:
    """Quality profile of a simulated system."""
    acc_if_retrieved: float = 0.85     # chance of the right answer when the gold passage is in context
    acc_if_missed: float = 0.10        # chance of the right answer when it is not
    abstain_unanswerable: float = 0.75 # chance of abstaining on an unanswerable question (if allowed)
    false_abstain: float = 0.05        # chance of abstaining on an answerable question it could answer
    paraphrase: float = 0.30           # share of right answers worded differently from the reference
    latency_s: float = 0.8


class SimulatedProvider:
    """Answers with a known quality profile. Item difficulty is fixed per question, noise per call."""

    def __init__(self, skills: dict[str, SimSkill], seed: int = 0, judge_se: float = 0.93, judge_sp: float = 0.85,
                 consistency: float = 0.85):
        self.skills = skills
        self.consistency = consistency
        self.seed = seed
        self.judge_se, self.judge_sp = judge_se, judge_sp

    def _rng(self, *parts) -> np.random.Generator:
        return np.random.default_rng(int(_key(self.seed, *parts)[:12], 16))

    def complete(self, system: str, user: str, *, model: str, effort: str | None = None, repeat: int = 0,
                 json_schema: dict | None = None, max_tokens: int = 300, hint: dict | None = None) -> Response:
        hint = hint or {}
        if hint.get("role") == "judge":
            return self._judge(hint, repeat)
        sk = self.skills[hint["system"]]
        # Difficulty is shared by every system and repeat: part comes from the article, part from the question.
        difficulty = self._rng("article", hint.get("article", "")).normal(0, 0.8) + \
            self._rng("item", hint["qid"]).normal(0, 1.8)
        call_rng = self._rng("call", hint["system"], hint["qid"], repeat)
        sticky_rng = self._rng("sticky", hint["system"], hint["qid"])   # same for every repeat of this system

        def draw(tag: str) -> float:
            """Mostly the same outcome on every repeat, sometimes a fresh one: real models are mostly consistent."""
            sticky = sticky_rng.random() if tag == "main" else self._rng("sticky", hint["system"], hint["qid"], tag).random()
            return sticky if call_rng.random() < self.consistency else call_rng.random()

        def p_adj(p):  # shift a probability by the item's difficulty on the logit scale
            p = min(max(p, 1e-4), 1 - 1e-4)
            z = np.log(p / (1 - p)) - difficulty
            return 1 / (1 + np.exp(-z))

        golds, plausible = hint.get("golds", []), hint.get("plausible", [])
        words = hint.get("context_words", ["unknown"])
        wrong = " ".join(call_rng.choice(words, size=min(2, len(words)), replace=False))
        meta = {}
        if hint["answerable"]:
            p_right = p_adj(sk.acc_if_retrieved if hint["retrieved_gold"] else sk.acc_if_missed)
            if hint["allow_abstain"] and draw("abstain") < sk.false_abstain:
                text, meta["sim_correct"] = ABSTAIN_TOKEN, False
            elif draw("main") < p_right:
                g = golds[0]
                text = (f"It was {g}." if call_rng.random() < 0.5 else f"{g} (according to the passage)") \
                    if call_rng.random() < sk.paraphrase else g
                meta["sim_correct"] = True
            else:
                text, meta["sim_correct"] = wrong, False
        else:
            if hint["allow_abstain"] and draw("main") < p_adj(sk.abstain_unanswerable):
                text = ABSTAIN_TOKEN
            else:
                text = plausible[0] if plausible and call_rng.random() < 0.7 else wrong
            meta["sim_correct"] = text == ABSTAIN_TOKEN
        tin = len(system + user) // 4
        return Response(text, tin, max(1, len(text) // 4), sk.latency_s * (0.7 + 0.6 * call_rng.random()),
                        0.0, False, meta)

    def _judge(self, hint: dict, repeat: int) -> Response:
        rng = self._rng("judge", hint["system"], hint["qid"], repeat)
        truth = hint["sim_correct"]
        says_correct = rng.random() < self.judge_se if truth else rng.random() > self.judge_sp
        verdict = "correct" if says_correct else "incorrect"
        text = json.dumps({"reasoning": "simulated judge", "verdict": verdict})
        return Response(text, 200, 30, 1.0, 0.0, False, {})
