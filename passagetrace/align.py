"""Exact text matching: seed on shared word trigrams, chain, then verify. Deterministic, no model."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, List, Sequence, Tuple

from .text import Token, zipf

SEED = 3


@dataclass
class Span:
    a0: int  # manuscript tokens [a0, a1)
    a1: int
    b0: int  # source tokens [b0, b1)
    b1: int
    matched: int
    positions: Tuple[int, ...]  # manuscript token positions that match exactly


class Index:
    """Trigram index of the manuscript, reused for every source."""

    def __init__(self, tokens: Sequence[Token]) -> None:
        self.w = [t.w for t in tokens]
        self.pos: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
        for i in range(len(self.w) - SEED + 1):
            self.pos[tuple(self.w[i: i + SEED])].append(i)

    def align(self, src: Sequence[Token], min_words: int = 12, density: float = 0.6, gap: int = 9, drift: int = 6) -> List[Span]:
        b = [t.w for t in src]
        seeds = []
        for j in range(len(b) - SEED + 1):
            for i in self.pos.get(tuple(b[j: j + SEED]), ()):
                seeds.append((i, j))
        seeds.sort()
        chains: List[List[int]] = []  # [i0, j0, i_last, j_last, seeds]
        live: List[List[int]] = []
        for i, j in seeds:
            live = [c for c in live if i - c[2] <= gap]
            best, cost = None, None
            for c in live:
                di, dj = i - c[2], j - c[3]
                if di > 0 and 0 < dj <= gap + drift and abs(di - dj) <= drift:
                    k = abs(di - dj) * 2 + di
                    if cost is None or k < cost:
                        best, cost = c, k
            if best is None:
                c = [i, j, i, j, 1]
                live.append(c)
                chains.append(c)
            else:
                best[2], best[3] = i, j
                best[4] += 1
        out = []
        for i0, j0, i1, j1, n in chains:
            a0, a1, b0, b1 = i0, i1 + SEED, j0, j1 + SEED
            if a1 - a0 < min_words * 0.8:
                continue
            pos: List[int] = []
            for m in SequenceMatcher(None, self.w[a0:a1], b[b0:b1], autojunk=False).get_matching_blocks():
                pos.extend(range(a0 + m.a, a0 + m.a + m.size))
            if len(pos) < min_words or len(pos) / max(a1 - a0, b1 - b0) < density:
                continue
            if sum(zipf(self.w[p]) < 5.0 for p in pos) < 4:  # needs content words, not only glue
                continue
            out.append(Span(a0, a1, b0, b1, len(pos), tuple(pos)))
        # keep the best of overlapping chains
        out.sort(key=lambda s: -s.matched)
        kept: List[Span] = []
        for s in out:
            if not any(s.a0 < k.a1 and k.a0 < s.a1 and min(s.a1, k.a1) - max(s.a0, k.a0) > 0.5 * (s.a1 - s.a0) for k in kept):
                kept.append(s)
        return sorted(kept, key=lambda s: s.a0)
