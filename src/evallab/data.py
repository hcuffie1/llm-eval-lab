"""The eval set: SQuAD 2.0 questions answered over a small document corpus.

SQuAD 2.0 (Rajpurkar, Jia and Liang, 2018) pairs Wikipedia paragraphs with
crowd-written questions. About half are answerable from the paragraph. The
other half were written to look answerable but are not, which makes the set
a clean test of whether a system says "I don't know" instead of guessing.

Here every paragraph in the dev set becomes one document in a retrieval
corpus, so each question is answered RAG-style: retrieve passages, then
answer from them. Because we know which paragraph each question came from,
retrieval failures and generation failures can be told apart.
"""
from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass, field

import numpy as np

SQUAD_URLS = [
    "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v2.0.json",
    "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
]
DEFAULT_PATH = os.path.join("data", "dev-v2.0.json")


@dataclass
class Doc:
    pid: str
    article: str
    text: str


@dataclass
class Item:
    qid: str
    question: str
    article: str          # cluster id: questions about the same article are correlated
    gold_pid: str         # the paragraph the question was written against
    answerable: bool
    answers: list[str] = field(default_factory=list)
    plausible: list[str] = field(default_factory=list)   # the tempting wrong answer for unanswerable items


def download_squad(path: str = DEFAULT_PATH) -> str:
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    last = None
    for url in SQUAD_URLS:
        try:
            urllib.request.urlretrieve(url, path + ".tmp")
            json.load(open(path + ".tmp"))
            os.replace(path + ".tmp", path)
            return path
        except Exception as err:
            last = err
    raise RuntimeError(f"Could not download SQuAD 2.0 dev: {last}")


def parse_squad(raw: dict) -> tuple[list[Doc], list[Item]]:
    docs, items = [], []
    for a_i, article in enumerate(raw["data"]):
        title = article["title"]
        for p_i, para in enumerate(article["paragraphs"]):
            pid = f"a{a_i:02d}p{p_i:03d}"
            docs.append(Doc(pid, title, para["context"]))
            for qa in para["qas"]:
                impossible = qa.get("is_impossible", False)
                answers = sorted({a["text"] for a in qa.get("answers", [])})
                plausible = sorted({a["text"] for a in qa.get("plausible_answers", [])})
                items.append(Item(qa["id"], qa["question"].strip(), title, pid, not impossible, answers, plausible))
    return docs, items


def load_squad(path: str = DEFAULT_PATH, download: bool = True) -> tuple[list[Doc], list[Item]]:
    if download:
        download_squad(path)
    with open(path) as f:
        return parse_squad(json.load(f))


def sample_items(items: list[Item], n: int, answerable_share: float = 0.5, seed: int = 13) -> list[Item]:
    """Fixed-seed sample with a set answerable / unanswerable split.

    A fixed seed means every system is graded on the same questions, which is
    what makes paired comparisons possible.
    """
    rng = np.random.default_rng(seed)
    pos = [it for it in items if it.answerable]
    neg = [it for it in items if not it.answerable]
    n_pos = int(round(n * answerable_share))
    pick_pos = rng.choice(len(pos), n_pos, replace=False)
    pick_neg = rng.choice(len(neg), n - n_pos, replace=False)
    out = [pos[i] for i in pick_pos] + [neg[i] for i in pick_neg]
    order = rng.permutation(len(out))
    return [out[i] for i in order]


def toy_squad() -> dict:
    """A tiny SQuAD-format dataset used by the tests (no download needed)."""
    topics = {
        "Volcanoes": [
            ("Mount Etna is on the island of Sicily and erupts often.", "Where is Mount Etna?", "Sicily"),
            ("Kilauea on Hawaii has erupted almost continuously since 1983.", "Since what year has Kilauea erupted?", "1983"),
            ("Vesuvius buried Pompeii in the year 79.", "What city did Vesuvius bury?", "Pompeii"),
        ],
        "Rivers": [
            ("The Nile flows north into the Mediterranean Sea.", "Into what sea does the Nile flow?", "the Mediterranean Sea"),
            ("The Amazon carries more water than any other river.", "Which river carries the most water?", "The Amazon"),
            ("The Danube passes through ten countries including Austria.", "How many countries does the Danube pass through?", "ten"),
        ],
        "Bridges": [
            ("The Golden Gate Bridge opened in 1937 in San Francisco.", "When did the Golden Gate Bridge open?", "1937"),
            ("Tower Bridge in London has two towers joined by walkways.", "How many towers does Tower Bridge have?", "two"),
            ("The Akashi Kaikyo Bridge in Japan has a central span of 1,991 metres.", "How long is the central span of the Akashi Kaikyo Bridge?", "1,991 metres"),
        ],
    }
    data = []
    n = 0
    for title, paras in topics.items():
        ps = []
        for ctx, q, ans in paras:
            n += 1
            qas = [{"id": f"q{n}", "question": q, "answers": [{"text": ans, "answer_start": ctx.find(ans)}],
                    "is_impossible": False},
                   {"id": f"u{n}", "question": f"Who first measured what is described here: {q.lower()}",
                    "answers": [], "plausible_answers": [{"text": ans, "answer_start": ctx.find(ans)}],
                    "is_impossible": True}]
            ps.append({"context": ctx, "qas": qas})
        data.append({"title": title, "paragraphs": ps})
    return {"version": "toy", "data": data}
