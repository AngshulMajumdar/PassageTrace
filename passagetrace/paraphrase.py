"""Reworded passages: a static embedding and shared rare terms shortlist text windows, a sentence model confirms them.

stage 0   static cosine >= 0.70, term overlap >= 0.25, static cosine + half the overlap >= SCREEN; best window per passage
stage 1   cosine + 0.15 * (idf-weighted share of the manuscript window's terms found in the source window) >= FIRST
stage 2   stage 1 + mean over the manuscript sentences of the best cosine with a source sentence >= THRESHOLD

Stage 2 is what tells "same content, sentence by sentence" from "same topic". Both cut-offs were set on the
development half of the benchmark (4 hand-written paraphrases against same-topic papers).
"""
from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .text import Manuscript, sentences, tokenize, zipf

STATIC = "minishlab/potion-base-8M"
MODEL = "BAAI/bge-small-en-v1.5"
SCREEN = 0.90
MOST = 3  # passages per paper that get the slower check
FIRST = 0.90
THRESHOLD = 1.79
_lock = threading.Lock()
_model = None
_static = None


def embed(texts: Sequence[str]) -> np.ndarray:
    global _model
    with _lock:
        if _model is None:
            from fastembed import TextEmbedding

            _model = TextEmbedding(MODEL)
        v = np.array(list(_model.embed(list(texts), batch_size=16)))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def coarse(texts: Sequence[str]) -> np.ndarray:
    """Static word-vector embeddings: about 20 ms for a whole paper."""
    global _static
    with _lock:
        if _static is None:
            from model2vec import StaticModel

            _static = StaticModel.from_pretrained(STATIC)
        v = np.asarray(_static.encode(list(texts)))
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def terms(words) -> Counter:
    """Content words, crudely stemmed so 'reconstruct' and 'reconstruction' agree, plus numbers of 2+ digits."""
    return Counter(w[:7] for w in words if (w.isdigit() and len(w) > 1) or (len(w) > 3 and not w.isdigit() and zipf(w) < 5.0))


def weight(t: str) -> float:
    if t.isdigit():
        return 1.0 if len(t) == 2 else 3.0
    return max(0.3, 6.0 - max(zipf(t), 1.5))


def windows(text: str, target: int = 60) -> List[Tuple[int, int]]:
    """Runs of whole sentences of about ``target`` words, one starting at every sentence."""
    sents = sentences(text)
    n = [len(text[s:e].split()) for s, e in sents]
    out, last = [], -1
    for i in range(len(sents)):
        j, k = i, 0
        while j < len(sents) and k < target:
            k += n[j]
            j += 1
        if k >= 25 and j != last and k <= 4 * target:
            out.append((sents[i][0], sents[j - 1][1]))
        last = j
    return out


@dataclass
class Match:
    passage: int
    a: int  # character span in the manuscript body
    b: int
    s: int  # character span in the source text
    e: int
    cosine: float
    overlap: float
    sentence: float = 0.0

    @property
    def score(self) -> float:
        return self.cosine + 0.15 * self.overlap

    @property
    def total(self) -> float:
        return self.score + self.sentence


class Finder:
    def __init__(self, ms: Manuscript, threshold: float = THRESHOLD, coarse_min: float = 0.70, overlap_min: float = 0.25) -> None:
        self.ms, self.threshold, self.coarse_min, self.overlap_min = ms, threshold, coarse_min, overlap_min
        self.w: List[Tuple[int, int, int]] = []  # start, end, passage with most of the window
        for a, b in windows(ms.body):
            q = max(ms.passages, key=lambda p: min(b, p.e) - max(a, p.s), default=None)
            if q is not None and min(b, q.e) > max(a, q.s) and q.risk > 0:
                self.w.append((a, b, q.i))
        self.t = [terms(t.w for t in tokenize(ms.body[a:b])) for a, b, _ in self.w]
        self.wt = [sum(map(weight, t)) for t in self.t]
        self.c = coarse([ms.body[a:b] for a, b, _ in self.w]) if self.w else None
        self.v: Dict[str, np.ndarray] = {}

    def scores(self, text: str, skip=frozenset()) -> List[Match]:
        """Best pair for each manuscript passage, before the thresholds."""
        W = windows(text)
        if not W or self.c is None:
            return []
        C = self.c @ coarse([text[s:e] for s, e in W]).T
        near, T, top = C.argmax(1), {}, {}
        for i, (a, b, q) in enumerate(self.w):
            j = int(near[i])
            if q in skip or len(self.t[i]) < 5 or C[i, j] < self.coarse_min:
                continue
            if j not in T:
                T[j] = terms(t.w for t in tokenize(text[W[j][0]: W[j][1]]))
            o = sum(weight(x) for x in self.t[i] if x in T[j]) / self.wt[i]
            rank = float(C[i, j]) + 0.5 * o
            if o >= self.overlap_min and rank >= SCREEN and rank > top.get(q, (0,))[0]:
                top[q] = (rank, i, j, o)
        if not top:
            return []
        top = dict(sorted(top.items(), key=lambda x: -x[1][0])[:MOST])  # a real source stands out; same-topic papers match weakly everywhere
        own = self._own([self.ms.body[self.w[i][0]: self.w[i][1]] for _, i, _, _ in top.values()])
        src = embed([text[W[j][0]: W[j][1]] for _, _, j, _ in top.values()])
        return [Match(q, *self.w[i][:2], *W[j], float(u @ v), o) for (q, (_, i, j, o)), u, v in zip(top.items(), own, src)]

    def _own(self, texts: List[str]) -> np.ndarray:
        """Embeddings of manuscript texts, computed once."""
        new = [t for t in dict.fromkeys(texts) if t not in self.v]
        if new:
            self.v.update(zip(new, embed(new)))
        return np.stack([self.v[t] for t in texts])

    def _sentences(self, m: Match, text: str) -> float:
        def cut(t, least):
            return [t[s:e] for s, e in sentences(t) if len(t[s:e].split()) >= least] or [t]

        A = cut(self.ms.body[m.a: m.b], 6)
        B = cut(text[max(0, m.s - 150): m.e + 150], 5)
        return float((self._own(A) @ embed(B).T).max(1).mean())

    def find(self, text: str, skip=frozenset()) -> List[Match]:
        out = []
        for m in self.scores(text, skip):
            if m.score >= FIRST:
                m.sentence = self._sentences(m, text)
                if m.total >= self.threshold:
                    out.append(m)
        return out
