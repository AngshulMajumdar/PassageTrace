"""The agent: FGAO decides which search to run next, the aligner measures what it achieved.

Goals.   The manuscript is cut into blocks j of consecutive passages. With r_i the amount of real prose in passage i
         and e_i the share of its words traced to a source,
             v_j = sum_i r_i e_i / sum_i r_i ,      w_j = (block prose) / (total prose).
         v_j is measured by the aligner, never claimed by a tool. Deficiency = prose not (yet) traced to a source.
Actions. phrase(j), keywords(j), follow(j), references, topic. Each one searches, opens the best new papers, and
         aligns every opened paper against the WHOLE manuscript, so one search can raise several goals.
Feedback pools per (tool, block): hits keep the agent on a block, misses move it on.
Cost.    1 per search request, 0.5 per paper opened (roughly their share of the running time).
"""
from __future__ import annotations

import itertools
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from fgao import Action, ActionSpec, Condition, FGAOConfig, FGAOController, Observation, Semantics
from rapidfuzz import fuzz

from .align import Index, Span
from .paraphrase import Finder, Match
from .crawl import Crawler, link_only
from .sources import (ADS, CORE, HAL, PMC, Arxiv, Crossref, EuropePMC, Exa, Http, OpenAlex, OpenIndex, Paper, Parallel, SemanticScholar,
                      SourceError, clean_title, name_papers, open_paper, surnames)
from .text import PLACE, Manuscript, Passage, author_names, keywords, names_in, phrases, raw_phrases, read, sentences, spread, tokenize


@dataclass
class Config:
    budget: Optional[float] = None  # search units; None: set from ``depth`` and the length of the manuscript
    depth: str = "standard"  # quick: the exact-phrase sweep only; standard and deep: then the agent digs further
    policy: str = "fgao"  # "fgao" | "fixed" (same tools in a fixed order, for comparison)
    exclude: Sequence[str] = ()  # DOIs, PMCIDs, arXiv ids or titles never to compare against
    paraphrase: bool = True
    web: bool = True  # also send single sentences to two web search services
    min_words: int = 12
    open_top: int = 2
    parallel: int = 4  # searches per round (FGAO's select_batch: only actions on different goals run together)
    block: int = 6  # passages per block
    cache: Optional[str] = None
    seconds: float = 900.0  # wall-clock limit
    files: Sequence[str] = ()  # papers the user already has, compared as well
    openalex_key: str = field(default="", repr=False)  # the user's own; empty: the app's


@dataclass
class Hit:
    paper: Paper
    spans: List[Span]
    reworded: List[Match]


@dataclass
class Step:
    n: int
    action: str
    note: str
    opened: List[str]
    cost: float
    left: float
    coverage: float


@dataclass
class Result:
    ms: Manuscript
    hits: Dict[str, Hit]
    opened: List[Paper]
    steps: List[Step]
    spent: float
    status: str
    own: List[Paper]
    problems: List[str]
    queries: List[Tuple[str, str]]
    seconds: float
    unprobed: int
    copies: List[Tuple[Paper, float]] = field(default_factory=list)
    links: List[Paper] = field(default_factory=list)
    missed: Dict[str, Tuple[int, int]] = field(default_factory=dict)  # host -> requests without an answer, requests made
    names: List[str] = field(default_factory=list)  # the manuscript's authors


WHOLE = 0.5  # a document holding at least this share of the manuscript is reported as another copy of it
FULL = 8  # results asked for per search
OPEN = 0.5  # cost of opening and comparing one paper, in units of one search request

Search = Tuple[str, List[Paper], int, int]  # note, papers found, how many to open, requests made


class Session:
    def __init__(self, ms: Manuscript, cfg: Config, engines=None, http: Optional[Http] = None) -> None:
        self.ms, self.cfg = ms, cfg
        self.http = http or Http(cfg.cache)
        h = self.http
        self.epmc, self.crossref, self.arxiv = EuropePMC(h), Crossref(h), Arxiv(h)
        self.pmc = PMC(h, self.epmc)
        self.engines = engines if engines is not None else [self.pmc, OpenIndex(h), HAL(h), CORE(h), OpenAlex(h, cfg.openalex_key), SemanticScholar(h), self.arxiv, ADS(h)]
        self.store = Parallel(h) if engines is None and cfg.web else None
        if self.store:
            self.engines += [Exa(h), self.store]
        self.crawler = Crawler()
        self.links: List[Paper] = []  # pages found but not opened
        self.budget = cfg.budget
        self.cites = {i for i, t in enumerate(ms.tokens) if any(a <= t.s < b for a, b in ms.cites)}
        self.has_web = any(hasattr(e, "sentences") for e in self.engines)
        self.index = Index(ms.tokens)
        self.finder = Finder(ms) if cfg.paraphrase else None
        P = [p for p in ms.passages if p.risk > 0.25 * (p.t1 - p.t0)]
        self.blocks: List[List[Passage]] = [P[i: i + cfg.block] for i in range(0, len(P), cfg.block)]
        if len(self.blocks) > 1 and len(self.blocks[-1]) < 2:
            last = self.blocks.pop()  # popped first: `blocks[-2] += blocks.pop()` would write to the wrong block
            self.blocks[-1] = self.blocks[-1] + last
        if self.budget is None:
            per_passage = {"quick": 0.0, "deep": 6.0}.get(cfg.depth, 0.8)  # what stage 2 may spend
            self.budget = 15 + per_passage * len(P) if per_passage else 0.0
        self.seen: Dict[str, Paper] = {}
        self.titles: Set[str] = set()
        self.hits: Dict[str, Hit] = {}
        self.own: List[Paper] = []
        self.copies: List[Tuple[Paper, float]] = []
        self.opened: List[Paper] = []
        self.cover: Dict[int, Set[int]] = {p.i: set() for p in ms.passages}  # matched token positions
        self.soft: Dict[int, float] = {p.i: 0.0 for p in ms.passages}  # reworded evidence
        self.phrase_round = {j: 0 for j in range(len(self.blocks))}
        self.kw_done: Set[int] = set()
        self.web_round = {j: 0 for j in range(len(self.blocks))}
        self.followed: Dict[int, Set[str]] = {j: set() for j in range(len(self.blocks))}
        self.ref_queue = list(ms.references)
        self.topic_round = 0
        self.queries: List[Tuple[str, str]] = []
        self.problems: List[str] = []
        self.names = author_names(ms.front + " " + ms.body[:3500])
        self.ex = [x.lower().strip().replace("https://doi.org/", "") for x in cfg.exclude if x.strip()]

    # ---------------------------------------------------------- goal values
    def e(self, p: Passage) -> float:
        exact = len(self.cover[p.i]) / max(1, p.t1 - p.t0)
        x = max(exact, self.soft[p.i])
        return 1.0 if x >= 0.8 else x

    def value(self, j: int) -> float:
        b = self.blocks[j]
        return sum(p.risk * self.e(p) for p in b) / sum(p.risk for p in b)

    def coverage(self) -> float:
        return sum(self.w[j] * self.value(j) for j in range(len(self.blocks)))

    @property
    def w(self) -> List[float]:
        t = [sum(p.risk for p in b) for b in self.blocks]
        return [x / sum(t) for x in t]

    def observe(self) -> Observation:
        n = len(self.blocks)
        pred = {"refs": bool(self.ref_queue), "topic": self.topic_round < 2}
        for j in range(n):
            pred[f"ph{j}"] = self.phrase_round[j] < 2 and bool(self._open_passages(j))
            pred[f"kw{j}"] = any(p.i not in self.kw_done for p in self._open_passages(j))
            pred[f"web{j}"] = self.has_web and any(not self.http.is_down(getattr(e, "URL", "//x/").split("/")[2]) for e in self.engines if hasattr(e, "sentences")) and self.web_round[j] < 3 and bool(self._open_passages(j))
            pred[f"hit{j}"] = bool(self._follow_target(j))
        return Observation({f"b{j}": self.value(j) for j in range(n)}, pred)

    def _open_passages(self, j: int) -> List[Passage]:
        """Passages of a block not yet explained by a source, most prose first."""
        return sorted((p for p in self.blocks[j] if self.e(p) < 0.5), key=lambda p: -p.risk)

    def _follow_target(self, j: int) -> Optional[Paper]:
        ids = {p.i for p in self.blocks[j]}
        best, k = None, 0
        for h in self.hits.values():
            if not h.paper.pmid or h.paper.id in self.followed[j] or not self._open_passages(j):
                continue
            n = sum(s.matched for s in h.spans if any(self.ms.passages[i].t0 < s.a1 and s.a0 < self.ms.passages[i].t1 for i in ids))
            n += 40 * sum(m.passage in ids for m in h.reworded)
            if n > k:
                best, k = h.paper, n
        return best if k >= 25 else None

    # ------------------------------------------------------------ searching
    def ask(self, engine, method: str, arg, *extra) -> Tuple[List[Paper], int]:
        host = getattr(engine, "URL", "").split("/")[2] if getattr(engine, "URL", "") else ""
        if not arg or getattr(engine, "off", False) or (self.http.is_down(host) and engine is not self.pmc):
            return [], 0
        self.queries.append((engine.name, " | ".join(arg) if isinstance(arg, (list, tuple)) else str(arg)))
        try:
            return getattr(engine, method)(arg, *extra), 1
        except (SourceError, ValueError, KeyError, etree_error()) as ex:
            msg = f"{engine.name}: {ex}"
            if msg not in self.problems:
                self.problems.append(msg)
            return [], 1

    def ask_all(self, calls) -> Tuple[List[List[Paper]], int]:
        if not calls:
            return [], 0
        with ThreadPoolExecutor(min(12, len(calls))) as ex:
            got = list(ex.map(lambda c: self.ask(*c), calls))
        return [f for f, _ in got], sum(c for _, c in got)

    def is_own(self, p: Paper) -> bool:
        ids = {x.lower() for x in (p.doi, p.pmcid, p.arxiv, p.pmid) if x}
        t = p.title.lower()
        if any(x in ids or (len(x) > 20 and fuzz.ratio(x, t) >= 92) for x in self.ex):
            return True
        c = re.split(r"\s[|–-]\s", clean_title(p.title).lower())[0] if p.kind == "web page" else p.title.lower()
        if len(c) > (15 if p.kind == "web page" else 20) and any(fuzz.ratio(c, x) >= 95 for x in [self.ms.title.lower(), *self.ex]) and (p.kind != "web page" or names_in(p.text or p.snippet, self.names)):
            return True  # same title and a shared author: this paper on another site
        if p.kind == "web page" and len(self.ms.title) > 30 and self.ms.title.lower() in (p.text or p.snippet)[:1500].lower():
            return True  # a repository or profile page that presents this manuscript
        head = " ".join(self.ms.front[:700].lower().split())  # titles often run over several lines
        return len(t) > 20 and (fuzz.ratio(t, self.ms.title.lower()) >= 92 or len(t) < len(head) and fuzz.partial_ratio(t, head) >= 93)

    def take(self, papers: Sequence[Paper], limit: int) -> List[Paper]:
        """Open up to ``limit`` new papers and compare each with the whole manuscript. Papers that arrive with text are free."""
        new: List[Paper] = []
        have = [p for p in papers if p.text and p.id not in self.seen]
        name_papers([p for p in have if self.index.align(tokenize(p.text), self.cfg.min_words)], self.http)
        room = limit
        snip = {id(p): sum(x.matched for x in self.index.align(tokenize(p.snippet), 8)) for p in papers if p.snippet and not p.text}
        papers = sorted(papers, key=lambda p: -snip.get(id(p), 0))  # stable: search order breaks ties
        for p in papers:
            t = "" if p.title.startswith("Untitled document") else re.sub(r"\W+", "", p.title.lower())
            if p.id in self.seen or (len(t) > 25 and t in self.titles):
                continue
            if not p.text and room <= 0:
                continue
            self.seen[p.id] = p
            if not (link_only(p.url) and not p.text):  # a page we may not open must not hide an open copy
                self.titles.add(t)
            if self.is_own(p):
                self.own.append(p)
                continue
            if not p.text and (link_only(p.url) or link_only(p.pdf)):
                p.note = p.note or "this site restricts automated access"
                p.pdf = "" if link_only(p.pdf) else p.pdf
            if not (p.text or p.pmcid or p.arxiv or p.pdf or p.snippet or (p.kind == "web page" and p.url)):
                p.access = "not available"  # known to exist, no open copy to compare with
                self.opened.append(p)
                self.titles.discard(t)
                continue
            new.append(p)
            room -= not p.text
        fetched = [p for p in new if not p.text]
        if new:
            with ThreadPoolExecutor(4) as ex:
                list(ex.map(lambda p: open_paper(p, self.http, self.crawler, self.store), new))
        for p in new:
            self.opened.append(p)
            if p.access in ("snippet only", "not available"):
                self.titles.discard(re.sub(r"\W+", "", p.title.lower()))
                if p.link:
                    self.links.append(p)
            if p.text and p.kind == "web page" and self.is_own(p):
                self.own.append(p)
            elif p.text:
                self.compare(p)
        return fetched

    def compare(self, p: Paper) -> None:
        spans = [s for s in self.index.align(p.tokens, self.cfg.min_words) if len(s.positions) - sum(x in self.cites for x in s.positions) >= 8]
        if sum(s.matched for s in spans) >= WHOLE * len(self.ms.tokens):  # another copy of the whole manuscript
            self.copies.append((p, sum(s.matched for s in spans) / len(self.ms.tokens)))
            return
        for s in spans:
            for q in self.ms.passages:
                if q.t0 < s.a1 and s.a0 < q.t1:
                    self.cover[q.i].update(x for x in s.positions if q.t0 <= x < q.t1)
        soft: List[Match] = []
        if self.finder:
            exact = set()
            for q in self.ms.passages:
                m = sum(1 for s in spans for x in s.positions if q.t0 <= x < q.t1)
                if m >= 0.4 * (q.t1 - q.t0):
                    exact.add(q.i)
            soft = self.finder.find(p.text, frozenset(exact))
            for m in soft:
                self.soft[m.passage] = max(self.soft[m.passage], 0.8)
        if spans or soft:
            self.hits[p.id] = Hit(p, spans, soft)

    def own_files(self) -> Optional[Step]:
        """Papers the user supplied: the only way to include one that is behind a login."""
        ps = []
        for f in self.cfg.files:
            try:
                m = read(f)
            except Exception as ex:
                self.problems.append(f"{f.rsplit('/', 1)[-1]}: could not be read ({ex})")
                continue
            ps.append(Paper(m.title or f.rsplit("/", 1)[-1], id=f"file:{f}", text=" ".join((m.front[:1500] + " " + m.body).split()), access="your file", kind="your file", found_by="your file"))
        if not ps:
            return None
        n = len(self.hits)
        for p in ps:
            p.tokens = tokenize(p.text)
            self.seen[p.id] = p
            self.opened.append(p)
            self.compare(p)
        return Step(0, "files", f"{len(ps)} paper(s) you supplied" + (f" → {len(self.hits) - n} matching" if len(self.hits) > n else ""), [p.title for p in ps], 0.0, self.budget, self.coverage())

    def open_copies(self, batch: int = 10, most: int = 50) -> Optional[Step]:
        """Papers found on sites that refuse programs (ResearchGate, publishers): look for an open copy by title."""
        shut = {}
        for p in self.opened:
            t = re.split(r"\s\|\s", clean_title(p.title))[0]
            if p.access in ("snippet only", "not available") and len(t) > 20 and len(t.split()) >= 3 and not t.startswith(("Untitled", "http")):
                shut.setdefault(t.lower(), (t, p))
        rank = lambda x: (x[1].id not in self.hits, x[1].kind != "web page")
        todo = [t for t, _ in sorted(shut.values(), key=rank)[:most]]
        engines = [e for e in self.engines if hasattr(e, "titles")]
        if not todo or not engines:
            return None
        found, n = self.ask_all([(e, "titles", todo[i: i + batch]) for i in range(0, len(todo), batch) for e in engines])
        got: List[Paper] = []
        for q in sorted((x for f in found for x in f), key=lambda x: not x.text):  # copies that came with their text first
            m = next((k for k in shut if fuzz.ratio(k, q.title.lower()) >= 95), None)
            if m and (q.text or q.arxiv or q.pdf or q.core):
                q.id, q.snippet = f"copy:{q.found_by}:{q.id}", ""
                got.append(q)
        before = len(self.hits)
        self.take(got, len(shut))
        done = {fuzz_key for q in got if q.access == "full text" or q.text for fuzz_key in shut if fuzz.ratio(fuzz_key, q.title.lower()) >= 95}
        for k in done:  # the full copy replaces the snippet or link
            t, p = shut[k]
            self.hits.pop(p.id, None)
            self.opened = [x for x in self.opened if x is not p]
            self.links = [x for x in self.links if clean_title(x.title).lower() != k]
        note = f"open copies of {len(todo)} papers that could not be opened: {len(done)} found"
        return Step(0, "copies", note + (f" → {len(self.hits) - before} new matching source(s)" if len(self.hits) > before else ""), [q.title for q in got if q.text], n, self.budget - self.spent, self.coverage())

    def name_pages(self) -> None:
        """Matching web pages carry no author list. Look the title up so the author's own papers are recognised."""
        # full names in the byline that a matching paper's author list confirms, e.g. "Majumdar A" and "Angshul Majumdar"
        top = self.ms.front[:1500] + " " + self.ms.body[:600]
        for h in self.hits.values():
            for sur, ini in surnames(h.paper):
                m = re.search(rf"\b({ini}[a-zà-ÿ'’\-]{{2,}})\s+(?:[A-Z]\.?\s+)?({re.escape(sur)})\b", top, re.I) if len(sur) > 3 else None
                n = f"{m.group(1)} {m.group(2)}".title() if m else ""
                if n and n not in self.names and not PLACE.search(n):
                    self.names.append(n)
        todo = [h for h in self.hits.values() if not h.paper.authors and len(h.paper.title) > 15 and not names_in(h.paper.text, self.names)]
        for h in sorted(todo, key=lambda h: -sum(s.matched for s in h.spans))[:8]:
            try:
                q = self.crossref.resolve(clean_title(h.paper.title))
            except (SourceError, ValueError, KeyError):
                continue
            if q and fuzz.ratio(q.title.lower(), clean_title(h.paper.title).lower()) >= 93:
                h.paper.authors, h.paper.doi = q.authors, h.paper.doi or q.doi

    # -------------------------------------------------------------- actions
    def phrase(self, j: int) -> Search:
        k = self.phrase_round[j]
        self.phrase_round[j] += 1
        # one short phrase per passage: short windows survive word swaps, and spreading them covers the whole block
        ps = [x for p in self._open_passages(j) for x in spread(self.ms, p, 2, length=(6, 5)[k])]
        engines = [e for e in self.engines if hasattr(e, "phrases")]
        raw = [x for p in self._open_passages(j) for x in raw_phrases(self.ms, p, 2, length=(7, 5)[k])]
        found, n = self.ask_all([(e, "phrases", raw if getattr(e, "raw", False) else ps, FULL) for e in engines])
        if any(getattr(e, "raw", False) for e in engines):
            n += 0.1 * len(raw)  # one quick request per phrase
        if len(ps) > 1 and any(len(f) >= FULL and not getattr(e, "raw", False) for e, f in zip(engines, found)):  # one common phrase floods the results: split the query
            half = len(ps) // 2
            more, c = self.ask_all([(e, "phrases", x, FULL) for e, f in zip(engines, found) if len(f) >= FULL and not getattr(e, "raw", False) for x in (ps[:half], ps[half:])])
            found, n = [f for e, f in zip(engines, found) if len(f) < FULL or getattr(e, "raw", False)] + more, n + c
        return f"exact phrases from section {j + 1}", _interleave(found), self.cfg.open_top + 2, n

    def web(self, j: int) -> Search:
        """One sentence from each unexplained passage, searched by meaning on the live web."""
        k = self.web_round[j]
        self.web_round[j] += 1
        qs = []
        for p in self._open_passages(j):
            ss = sorted((x for x in (p.text[a:b].strip() for a, b in sentences(p.text)) if 8 <= len(x.split())), key=len, reverse=True)
            if len(ss) > k:
                qs.append(" ".join(ss[k].split()[:40]))
        engines = [e for e in self.engines if hasattr(e, "sentences")]
        up = [e for e in engines if not self.http.is_down(getattr(e, "URL", "//x/").split("/")[2])]
        if not up:
            return f"live web search has no free allowance left for section {j + 1}", [], 0, 0
        # each sentence goes to one service in turn, so the small free allowances last for the whole manuscript
        found, n = self.ask_all([(up[(i + j + k) % len(up)], "sentences", [q]) for i, q in enumerate(qs)])
        return f"sentences from section {j + 1} on the live web", _interleave(found), len(qs) + 2, 0.3 * n

    def keyword(self, j: int, only: Optional[Passage] = None) -> Search:
        p = only or next((p for p in self._open_passages(j) if p.i not in self.kw_done), None)
        if p is None:
            return f"section {j + 1} has nothing left to search", [], 0, 0
        self.kw_done.add(p.i)
        ws = keywords(self.ms, p, 8)
        if len(ws) < 4:
            return f"passage {p.i + 1} has too few technical terms to search", [], 0, 0
        found, n = self.ask_all([(e, "keywords", ws) for e in self.engines if hasattr(e, "keywords")])
        return f"technical terms of passage {p.i + 1}: {', '.join(ws)}", _interleave(found), self.cfg.open_top, n

    def follow(self, j: int) -> Search:
        t = self._follow_target(j)
        self.followed[j].add(t.id)
        ws = [w for p in self._open_passages(j)[:3] for w in keywords(self.ms, p, 3)]
        f, n = self._linked(t, ws)
        return f"papers citing or cited by “{t.title[:70]}”", f, self.cfg.open_top, n

    def _linked(self, t: Paper, ws: List[str]) -> Tuple[List[Paper], int]:
        if not ws:
            return [], 0
        self.queries.append((self.epmc.name, "linked to " + t.title[:60] + ": " + " | ".join(ws)))
        try:
            return self.epmc.linked(t, ws), 1
        except (SourceError, ValueError) as ex:
            self.problems.append(f"{self.epmc.name}: {ex}")
            return [], 1

    def references(self) -> Search:
        batch, self.ref_queue = self.ref_queue[:8], self.ref_queue[8:]
        dois, arx, n, meta = [], [], 0, []
        for r in batch:
            d = re.search(r"10\.\d{4,9}/[^\s,;\"<>]+", r)
            a = re.search(r"arXiv[:\s]*(\d{4}\.\d{4,5})", r, re.I)
            if d:
                dois.append(d.group().rstrip(".)]").lower())
            elif a and a.group(1) >= "2211":  # older arXiv papers are already covered by the open index
                arx.append(a.group(1))
        rest = [r for r in batch if not re.search(r"10\.\d{4,9}/|arXiv[:\s]*\d{4}\.\d{4,5}", r, re.I)]
        if not self.http.is_down("api.crossref.org"):
            with ThreadPoolExecutor(4) as ex:
                got = list(ex.map(self._resolve, rest))
            n += len(rest)
            dois += [p.doi for p in got if p]
        found = []
        if dois:
            f, c = self.ask(self.pmc, "dois", dois)
            found += f
            n += c
        found += [Paper(f"arXiv:{a}", arxiv=a, found_by="reference list") for a in arx]
        for p in found:
            p.found_by = "reference list"
        return f"{len(batch)} papers from the reference list", [p for p in found if p.pmcid or p.arxiv], len(batch), n

    def _resolve(self, r: str) -> Optional[Paper]:
        try:
            return self.crossref.resolve(r)
        except (SourceError, ValueError, KeyError):
            return None

    def topic(self) -> Search:
        self.topic_round += 1
        t = [w for w in tokenize(self.ms.title)]
        from .text import zipf

        ws = sorted({x.w for x in t if len(x.w) > 3 and x.w.isalpha()}, key=zipf)
        ws = ws[:3] if self.topic_round == 1 else ws[1:6]
        found, n = self.ask_all([(e, "keywords", ws, 8) for e in self.engines if hasattr(e, "keywords")])
        return f"papers on the same topic: {', '.join(ws)}", _interleave(found), 5, n

    def execute(self, tool: str, j: Optional[int], only: Optional[Passage] = None) -> Search:
        if j is None:
            return getattr(self, tool)()
        return self.keyword(j, only) if tool == "keywords" else getattr(self, tool)(j)

    # ------------------------------------------------------------- policies
    def controller(self) -> FGAOController:
        n = len(self.blocks)
        goals = [Condition(f"b{j}", self.w[j]) for j in range(n)]
        A: List[ActionSpec] = []
        every = lambda g: {f"b{j}": g for j in range(n)}
        for j in range(n):
            A.append(ActionSpec(Action.of("phrase", {"block": j}), Semantics({f"b{j}": 0.20}, produces={f"hit{j}": 0.15}, requires_predicates=frozenset({f"ph{j}"}), cost=5), ("phrase", j)))
            A.append(ActionSpec(Action.of("web", {"block": j}), Semantics({f"b{j}": 0.12}, produces={f"hit{j}": 0.1}, requires_predicates=frozenset({f"web{j}"}), cost=6), ("web", j)))
            A.append(ActionSpec(Action.of("keywords", {"block": j}), Semantics({f"b{j}": 0.06}, produces={f"hit{j}": 0.06}, requires_predicates=frozenset({f"kw{j}"}), cost=2.5), ("keywords", j)))
            A.append(ActionSpec(Action.of("follow", {"block": j}), Semantics({f"b{j}": 0.12}, requires_predicates=frozenset({f"hit{j}"}), cost=2.5), ("follow", j)))
        A.append(ActionSpec(Action.of("references"), Semantics(every(0.02), requires_predicates=frozenset({"refs"}), cost=8)))
        A.append(ActionSpec(Action.of("topic"), Semantics(every(0.02), requires_predicates=frozenset({"topic"}), cost=6)))
        return FGAOController(goals, A, FGAOConfig(nu=2.0, lam=0.1), budget=self.budget)

    def fixed_order(self) -> Iterator[Tuple[str, Optional[int], Optional[Passage]]]:
        """Baseline after the sweep: topic, references, then every passage's terms, riskiest first."""
        yield "topic", None, None
        while self.ref_queue:
            yield "references", None, None
        for p in sorted((p for b in self.blocks for p in b), key=lambda p: -p.risk):
            yield "keywords", next(j for j, b in enumerate(self.blocks) if p in b), p

    def run(self) -> Iterator[Step]:
        t0, self.spent, self.status, k = time.time(), 0.0, "STALLED", 0
        # stage 1, every policy: exact phrases, then (unless quick) web sentences, over the whole manuscript, outside the budget
        sweep = [("phrase", j, None) for j in range(len(self.blocks))]
        if self.has_web and self.budget > 0:
            sweep += [("web", j, None) for j in range(len(self.blocks))]
        ctrl = order = None
        while True:
            if time.time() - t0 > self.cfg.seconds:
                self.status = "TIME LIMIT"
                break
            acts = None
            if sweep:
                todo, sweep = sweep[: self.cfg.parallel], sweep[self.cfg.parallel:]
            elif self.budget <= 0:
                self.status = "SWEEP DONE"
                break
            elif self.cfg.policy == "fgao":  # stage 2: FGAO decides where to dig
                ctrl = ctrl or self.controller().reset(self.observe())
                stop = ctrl.should_stop()
                if stop is not None:
                    self.status = stop
                    break
                acts = [d.action for d in ctrl.select_batch(self.cfg.parallel)]
                todo = [(a.tool, a.arg("block"), None) for a in acts]
            else:
                if self.spent >= self.budget:
                    self.status = "BUDGET_EXHAUSTED"
                    break
                order = order or self.fixed_order()
                todo = list(itertools.islice(order, self.cfg.parallel))
                if not todo:
                    break
            with ThreadPoolExecutor(len(todo)) as ex:
                results = list(ex.map(lambda x: self.execute(*x), todo))
            costs, steps, in_budget = [], [], acts is not None or order is not None
            for (tool, _, _), (note, found, limit, n) in zip(todo, results):
                before = len(self.hits)
                new = self.take(found, limit)
                costs.append(max(0.5, n + OPEN * len(new)))
                self.spent += costs[-1] if in_budget else 0.0
                k += 1
                if len(self.hits) > before:
                    note += f" → {len(self.hits) - before} new matching source(s)"
                steps.append(Step(k, tool, note, [p.title for p in new], costs[-1], self.budget - self.spent, self.coverage()))
            if acts is not None:
                ctrl.update_batch(acts, self.observe(), costs)
            yield from steps


def etree_error():
    from lxml.etree import LxmlError

    return LxmlError


def _interleave(lists: List[List[Paper]]) -> List[Paper]:
    out = []
    for i in range(max((len(x) for x in lists), default=0)):
        out += [x[i] for x in lists if i < len(x)]
    return out


def run(ms: Manuscript, cfg: Optional[Config] = None, on_step: Optional[Callable[[Step], None]] = None, **kw) -> Result:
    gen = stream(ms, cfg, **kw)
    while True:
        try:
            s = next(gen)
            if on_step:
                on_step(s)
        except StopIteration as e:
            return e.value


def stream(ms: Manuscript, cfg: Optional[Config] = None, **kw):
    """Yields a Step after every action and returns the Result."""
    cfg = cfg or Config()
    if not any(p.risk > 0.25 * (p.t1 - p.t0) for p in ms.passages):
        raise ValueError("No readable prose found. If this is a scanned PDF, run OCR on it first.")
    t0, S, steps = time.time(), Session(ms, cfg, **kw), []
    s = S.own_files()
    if s:
        steps.append(s)
        yield s
    for s in S.run():
        steps.append(s)
        yield s
    s = S.open_copies()
    if s:
        steps.append(s)
        yield s
    unprobed = sum(1 for j, b in enumerate(S.blocks) for p in b if S.phrase_round[j] == 0 and p.i not in S.kw_done)
    S.name_pages()
    probs = S.problems + [f"{h}: {w}" for h, w in S.http.trouble.items() if not any(h in q for q in S.problems)]
    return Result(ms, S.hits, S.opened, steps, S.spent, S.status, S.own, probs, S.queries, time.time() - t0, unprobed, S.copies, S.links, {h: (S.http.missed[h], S.http.asked.get(h, 0)) for h in S.http.missed}, S.names)


def check(path: str, cfg: Optional[Config] = None, **kw) -> Result:
    return run(read(path), cfg, **kw)
