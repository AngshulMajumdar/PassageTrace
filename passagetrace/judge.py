"""The judge: a language model that says what kind of overlap each match is. It never changes the raw figure.

The model answers one narrow two-way question per match, read from the scores of the two answer letters, so there is
no free text to parse and the same input gives the same answer. Everything that can be settled by a rule is:
citation strings, a shared author, and whether the source is credited next to the passage.

    exact match     standard wording, or wording specific to one paper?       (model)
    reworded match  the same specific statement, or only the same topic?      (model)
    credited        is the source cited within a sentence of the passage?     (rule)
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

MODEL = os.environ.get("JUDGE_MODEL", "Qwen/Qwen3.5-9B")

EXACT = """You help a journal editor sort text that a manuscript shares word for word with an earlier paper.

{x} = STANDARD. Wording that independent authors routinely write in much the same way: section roadmaps, usual statistics, hardware or training settings, textbook definitions of diseases, metrics or functions, names of institutions, funding and thanks, strings of citations.
{y} = SPECIFIC. Sentences composed by particular authors: their own ideas, reasoning, findings, interpretation, or descriptions of their own method, data, results or view of the literature.

Text: "Statistical analysis was performed in SPSS. A p value below 0.05 was considered significant."
Answer: {x}
Text: "We believe the drop appears because the operators had already learned to ignore the alarm, so the new threshold changed nothing in practice."
Answer: {y}
Text: "Dropout with rate 0.5 was used, and the model was trained with SGD for 50 epochs."
Answer: {x}
Text: "The proposed gate first compares the two streams and passes on only the one with lower entropy, which keeps noisy frames out of the memory."
Answer: {y}
Text: "Asthma is a chronic inflammatory disease of the airways."
Answer: {x}

Text: "{a}"
Is this {x} (STANDARD) or {y} (SPECIFIC)? If it has both, go by the larger part. Answer with one letter."""

REWORDED = """You help a journal editor compare a manuscript passage with a passage from an earlier paper. The words differ.

{x} = SAME TOPIC. They discuss the same subject or share common background facts, but what each one actually states is different.
{y} = SAME STATEMENTS. One could be a rewrite of the other: most of the particular details, numbers, steps or reasons of the manuscript passage are also in the earlier passage.

Manuscript: "Sleep loss is common among nurses. We tested whether shorter shifts reduce medication errors."
Earlier paper: "Nurses often sleep badly. This survey asks how night work affects their family life."
Answer: {x}
Manuscript: "Errors fell by a third once shifts were capped at eight hours, chiefly because handovers happened in daylight."
Earlier paper: "Limiting shifts to eight hours cut mistakes by 33 percent. The main reason was that handover no longer took place at night."
Answer: {y}

Manuscript: "{a}"
Earlier paper: "{b}"
Is this {x} (SAME TOPIC) or {y} (SAME STATEMENTS)? Answer with one letter."""


class Judge:
    """Loads the model once. ``score`` must run on the GPU when there is one."""

    def __init__(self, name: str = MODEL, device: Optional[str] = None, batch: int = 32) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        self.torch, self.name, self.batch = torch, name, batch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16).eval().to(self.device)
        self.ids = [self.tok.encode(x, add_special_tokens=False)[0] for x in ("A", "B")]

    def score(self, items: Sequence[Tuple[str, str, str]]) -> List[float]:
        """For (kind, manuscript text, source text): probability that it is SPECIFIC / SAME STATEMENTS.

        Each question is asked twice with the letters swapped and averaged, which cancels a model's liking for a letter.
        """
        chats = [self.tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for q in questions(items)]
        order = sorted(range(len(chats)), key=lambda i: len(chats[i]))  # similar lengths together, little padding
        diff = [0.0] * len(chats)  # score of B minus score of A
        self.tok.padding_side = "left"
        with self.torch.inference_mode():
            for k in range(0, len(order), self.batch):
                part = order[k: k + self.batch]
                x = self.tok([chats[i] for i in part], return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
                z = self.model(**x, logits_to_keep=1).logits[:, -1, self.ids].float()
                for i, d in zip(part, (z[:, 1] - z[:, 0]).tolist()):
                    diff[i] = d
        return combine(diff)


class RemoteJudge:
    """The same questions put to any server that speaks the OpenAI chat format and returns token log-probabilities
    (llama.cpp, vLLM, Ollama, LM Studio ...). Nothing is loaded here, so torch is not needed."""

    def __init__(self, url: str, name: str, key: str = "", parallel: int = 4) -> None:
        import requests

        self.url, self.name, self.parallel = url.rstrip("/") + "/chat/completions", name, parallel
        self.s = requests.Session()
        if key:
            self.s.headers["Authorization"] = f"Bearer {key}"

    def _ask(self, q: str) -> float:
        body = {"model": self.name, "messages": [{"role": "user", "content": q}], "max_tokens": 1, "temperature": 0, "logprobs": True,
                "top_logprobs": 20, "chat_template_kwargs": {"enable_thinking": False}}
        r = self.s.post(self.url, json=body, timeout=300)
        if r.status_code != 200:
            raise RuntimeError(f"the judge's server answered {r.status_code}: {r.text[:200]}")
        c = r.json()["choices"][0]
        try:
            top = c["logprobs"]["content"][0]["top_logprobs"]
        except (KeyError, IndexError, TypeError):
            raise RuntimeError("the judge's server returned no token log-probabilities; it needs to support logprobs")
        best: Dict[str, float] = {}
        for t in top:
            k = t["token"].strip()
            best[k] = max(best.get(k, -1e9), t["logprob"])
        if "A" not in best and "B" not in best:
            raise RuntimeError(f"the model did not answer with a letter (it began with {top[0]['token']!r}); switch off its thinking mode")
        low = min(t["logprob"] for t in top)  # a letter outside the top 20 is at most this likely
        return best.get("B", low) - best.get("A", low)

    def score(self, items: Sequence[Tuple[str, str, str]]) -> List[float]:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(self.parallel) as ex:
            return combine(list(ex.map(self._ask, questions(items))))


def questions(items: Sequence[Tuple[str, str, str]]) -> List[str]:
    """Two per item: the second has the answer letters swapped."""
    return [(EXACT if kind == "exact" else REWORDED).format(x=x, y=y, a=cut(a), b=cut(b)) for kind, a, b in items for x, y in (("A", "B"), ("B", "A"))]


def combine(diff: Sequence[float]) -> List[float]:
    """Score of B minus score of A for each question -> probability that each item is SPECIFIC / SAME STATEMENTS."""
    out = []
    for n in range(0, len(diff), 2):
        s = (diff[n] - diff[n + 1]) / 2
        out.append(1 / (1 + math.exp(-max(-50.0, min(50.0, s)))))
    return out


def load_judge(where: str = "", model: str = "", key: str = ""):
    """``where``: "local" loads the model with transformers, an http(s) address uses that server, "none" switches the judge off.
    Empty arguments are read from JUDGE, JUDGE_MODEL and JUDGE_API_KEY; without JUDGE there is no judge."""
    where = (where or os.environ.get("JUDGE", "none")).strip()
    model, key = model or MODEL, key or os.environ.get("JUDGE_API_KEY", "")
    if where in ("", "none"):
        return None
    if where == "local":
        return Judge(model)
    if where.startswith(("http://", "https://")):
        return RemoteJudge(where, model, key)
    raise ValueError('the judge must be "local", "none" or the address of a server, such as http://localhost:8080/v1')


def cut(t: str, n: int = 170) -> str:
    w = t.replace('"', "'").split()
    return " ".join(w) if len(w) <= n else " ".join(w[:n]) + " …"


# ------------------------------------------------------------------ verdicts
LABELS: Dict[str, Tuple[str, bool]] = {  # label -> (what the report calls it, needs attention)
    "uncredited_copy": ("Copied without credit", True),
    "credited_copy": ("Source cited, but copied word for word", True),
    "unclear": ("Unclear, please read", True),
    "own_copy": ("Same author's earlier wording", False),
    "standard": ("Standard wording", False),
    "same_numbers": ("Same numbers as another paper", True),
    "cited_numbers": ("Numbers also in a cited paper", False),
    "own_numbers": ("Same numbers as the author's earlier paper", False),
    "uncredited_rewording": ("Reworded without credit", True),
    "credited_rewording": ("Reworded, source cited", False),
    "own_rewording": ("Same author's earlier work, reworded", False),
    "same_topic": ("Same topic only", False),
}
LOW, HIGH = 0.35, 0.65  # between these the judge is not sure, and the match stays in the attention group


@dataclass
class Match:
    kind: str  # exact | reworded
    a: str
    b: str
    own: bool  # the source shares an author with the manuscript
    listed: bool  # the source is in the reference list
    near: bool  # ... and is cited next to this passage
    words: int = 0
    label: str = ""
    why: str = ""
    p: Optional[float] = None

    @property
    def attention(self) -> bool:
        return bool(self.label) and LABELS[self.label][1]


def numeric(t: str) -> bool:
    """Is this mostly results (178596, 0.47, -28.21) rather than prose or an equation?"""
    w = t.split()
    k = sum(bool(re.fullmatch(r"[(\[]?[-−+]?(?:\d{2,}|\d*\.\d+)%?[)\],;]?", x)) for x in w)
    return k >= 8 and k >= 0.4 * len(w)


def decide(m: Match, p: float) -> Match:
    m.p = p
    credit = ("The source is cited next to this passage." if m.near else
              "The source is in the reference list, but is not cited next to this passage." if m.listed else "The source is not in the reference list.")
    if m.kind == "exact" and numeric(m.a):  # tables and result lists are not a question of wording
        if m.own:
            m.label, m.why = "own_numbers", "Mostly numbers, and the source shares an author. Check that these results are meant to be the same in both papers."
        elif m.listed:
            m.label, m.why = "cited_numbers", "Mostly numbers. " + credit
        else:
            m.label, m.why = "same_numbers", "Mostly numbers, matching a table or figure in the source. " + credit
    elif m.kind == "exact":
        if p < LOW:
            m.label, m.why = "standard", "The judge reads this as wording many authors use."
        elif m.own:
            m.label, m.why = "own_copy", "The source shares an author with this manuscript."
        elif p < HIGH:
            m.label, m.why = "unclear", "The judge could not tell standard wording from original writing. " + credit
        elif m.near:
            m.label, m.why = "credited_copy", "The wording is specific to the source. " + credit + " Quotation marks or rewording may be needed."
        else:
            m.label, m.why = "uncredited_copy", "The wording is specific to the source. " + credit
    else:
        if p < 0.5:
            m.label, m.why = "same_topic", "The judge reads these as different statements about the same subject."
        elif m.own:
            m.label, m.why = "own_rewording", "The source shares an author with this manuscript."
        elif m.near:
            m.label, m.why = "credited_rewording", "It restates the source's points. " + credit
        else:
            m.label, m.why = "uncredited_rewording", "It restates the source's points. " + credit
    return m


def judge_all(ms: Sequence[Match], score: Callable[[List[Tuple[str, str, str]]], List[float]]) -> None:
    ps = score([(m.kind, m.a, m.b) for m in ms]) if ms else []
    for m, p in zip(ms, ps):
        decide(m, p)


def examples(path: Optional[str] = None) -> List[dict]:
    return json.loads(Path(path or Path(__file__).with_name("judge_examples.json")).read_text(encoding="utf-8"))


def self_test(score, path: Optional[str] = None) -> dict:
    """Accuracy on labelled examples: {"kind": "exact"|"reworded", "label": 0|1, "a": ..., "b": ...}."""
    X = examples(path)
    P = score([(x["kind"], x["a"], x.get("b", "")) for x in X])
    out = {"n": len(X), "right": 0, "groups": {}, "wrong": []}
    names = {("exact", 0): "standard wording", ("exact", 1): "wording specific to one paper", ("reworded", 0): "same topic only", ("reworded", 1): "same statements, reworded"}
    for x, p in zip(X, P):
        ok, g = (p >= 0.5) == bool(x["label"]), out["groups"].setdefault(names[(x["kind"], int(x["label"]))], [0, 0])
        g[0] += ok
        g[1] += 1
        out["right"] += ok
        if not ok:
            out["wrong"].append({"should_be": names[(x["kind"], int(x["label"]))], "p": round(p, 2), "text": x["a"][:300]})
    return out
