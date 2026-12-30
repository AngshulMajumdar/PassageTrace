"""Turns a Result into numbers and a self-contained HTML report. Scores come from exact word matches only."""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from rapidfuzz import fuzz

from .agent import Hit, Result
from .judge import LABELS
from .judge import Match as Judged
from .paraphrase import Match
from .sources import Paper, surnames
from .text import names_in, standard

COLORS = ["#c0392b", "#1f6fb2", "#2e7d4f", "#8e44ad", "#b9770e", "#0e7c86", "#ad1457", "#5d6d1e", "#4a5fc1", "#7b4b2a"]


STRONG = 1.90


@dataclass
class Item:
    """One matching source after attribution."""

    n: int
    hit: Hit
    own: Set[int]  # manuscript tokens credited to this source
    total: int  # tokens it matches, including those credited to others
    cited: bool
    same_author: bool

    @property
    def paper(self) -> Paper:
        return self.hit.paper


@dataclass
class Summary:
    overall: float
    words: int
    matched: int
    items: List[Item]
    reworded: List[Tuple[Match, Item]]
    owner: Dict[int, int]  # token -> item number
    judged: Dict[Tuple, Judged] = field(default_factory=dict)  # what the judge said, by match
    judge: str = ""  # model name, or empty when no judge ran
    judge_note: str = ""

    @property
    def attention(self) -> float:
        return 100 * sum(m.words for m in self.judged.values() if m.kind == "exact" and m.attention) / self.words

    @property
    def uncited_own(self) -> float:
        """The authors' own earlier text and numbers, from papers the reference list leaves out."""
        return 100 * sum(m.words for m in self.judged.values() if m.label in ("own_copy", "own_numbers") and not m.listed) / self.words


def _same_author(p: Paper, front: str) -> bool:
    n = 0
    for sur, ini in surnames(p):
        s = re.escape(sur)
        if len(sur) > 3 and re.search(rf"\b{ini}[\w.\-]*\s+(?:[\w.\-]+\s+)?{s}\b|\b{s},?\s+{ini}", front):
            n += 1
    return n >= 1


def _cited(p: Paper, refs: List[str]) -> bool:
    t = p.title.lower()
    for r in refs:
        l = r.lower()
        if (p.doi and p.doi in l) or (p.arxiv and p.arxiv in l) or (len(t) > 20 and fuzz.partial_ratio(t, l) >= 90):
            return True
    return False


def summarise(r: Result, skip_quotes: bool = True) -> Summary:
    ms = r.ms
    quoted = {i for i, t in enumerate(ms.tokens) if any(a <= t.s < b for a, b in ms.quoted)} if skip_quotes else set()
    quoted |= {i for i, t in enumerate(ms.tokens) if any(a <= t.s < b for a, b in ms.cites)}  # shared citations are not copying
    ok = lambda sp: not standard(ms.body[ms.tokens[sp.a0].s: ms.tokens[sp.a1 - 1].e])
    left = {k: {x for sp in h.spans if ok(sp) for x in sp.positions} - quoted for k, h in r.hits.items()}
    total = {k: len(v) for k, v in left.items()}
    items: List[Item] = []
    owner: Dict[int, int] = {}
    taken: Set[int] = set()
    # greedy cover: each source is credited only with words no larger source already explains
    while True:
        # on near-ties prefer a paper with an author list over an anonymous web copy of it
        k = max(left, key=lambda k: len(left[k] - taken) * (1.0 if r.hits[k].paper.authors else 0.85), default=None)
        if k is None or len(left[k] - taken) < 8:
            break
        own = left.pop(k) - taken
        taken |= own
        items.append(Item(len(items) + 1, r.hits[k], own, total[k], False, False))
        owner.update({x: len(items) for x in own})
    # a passage that weakly resembles several independent papers is common background, not rewording of one of them
    seen: Dict[int, int] = {}
    for h in r.hits.values():
        for q in {m.passage for m in h.reworded}:
            seen[q] = seen.get(q, 0) + 1
    best: Dict[int, Tuple[Match, Hit]] = {}
    for h in r.hits.values():
        for m in h.reworded:
            if seen[m.passage] >= 3 and m.total < STRONG or standard(ms.body[m.a: m.b]):
                continue
            ex = sum(1 for i, t in enumerate(ms.tokens) if m.a <= t.s < m.b and i in taken)
            if ex > 20:
                continue
            if m.passage not in best or m.total > best[m.passage][0].total:
                best[m.passage] = (m, h)
    by = {id(it.hit): it for it in items}
    reworded = []
    for i in sorted(best):
        m, h = best[i]
        if id(h) not in by:
            by[id(h)] = Item(len(items) + 1, h, set(), total.get(h.paper.id, 0), False, False)
            items.append(by[id(h)])
        reworded.append((m, by[id(h)]))
    for it in items:
        it.cited = _cited(it.paper, ms.references)
        it.same_author = _same_author(it.paper, ms.front) or (not it.paper.authors and names_in(it.paper.text, r.names))
    n = max(1, len(ms.tokens) - len(quoted))
    return Summary(100 * len(taken) / n, n, len(taken), items, reworded, owner)


def pairs(r: Result, it: Item) -> List[Tuple[int, int, str, str, int]]:
    """(start, end, manuscript text, source text, matched words) for the spans credited to a source."""
    out = []
    ms, p = r.ms, it.paper
    for s in it.hit.spans:
        k = sum(x in it.own for x in s.positions)
        if k >= 8:
            a, b = ms.tokens[s.a0].s, ms.tokens[s.a1 - 1].e
            out.append((a, b, ms.body[a:b], p.text[p.tokens[s.b0].s: p.tokens[s.b1 - 1].e], k))
    return out


def _cited_near(it: Item, ms, a: int, b: int) -> bool:
    """Is the source cited inside the passage or in the text right around it?"""
    ctx = ms.body[max(0, a - 160): b + 160]
    p = it.paper
    for i, ref in enumerate(ms.references):
        if not _cited(p, [ref]):
            continue
        m = re.match(r"\s*\[?(\d{1,3})[\].]", ref)
        n = int(m.group(1)) if m else i + 1
        for g in re.findall(r"\[([\d,;\s–\-]+)\]", ctx):
            for part in re.split(r"[,;]", g):
                x = [int(v) for v in re.findall(r"\d+", part)]
                if x and x[0] <= n <= x[-1]:
                    return True
        for lo, hi in re.findall(r"\[(\d+)\]\s*[–\-]\s*\[(\d+)\]", ctx):
            if int(lo) <= n <= int(hi):
                return True
        y = re.search(r"\b(?:19|20)\d\d", ref)
        for sur, _ in surnames(p)[:1] or [(w, "") for w in re.findall(r"[A-Z][a-z'’\-]{2,}", ref)[:1]]:
            if y and re.search(rf"\b{re.escape(sur)}\b.{{0,60}}?{y.group()}", ctx):
                return True
    return False


def matches(r: Result, s: Summary) -> Dict[Tuple, Judged]:
    """Every match in the report as a question for the judge."""
    out: Dict[Tuple, Judged] = {}
    for it in s.items:
        used: Set[int] = set()  # overlapping matches must not count a word twice
        spans = [s_ for s_ in it.hit.spans if sum(x in it.own for x in s_.positions) >= 8]
        for (a, b, x, y, _), s_ in zip(pairs(r, it), spans):
            new = {q for q in s_.positions if q in it.own} - used
            used |= new
            out[(it.n, a, b)] = Judged("exact", x, y, it.same_author, it.cited, _cited_near(it, r.ms, a, b), len(new))
    for m, it in s.reworded:
        out[("rw", m.a, m.b)] = Judged("reworded", r.ms.body[m.a: m.b], it.paper.text[m.s: m.e], it.same_author, it.cited, _cited_near(it, r.ms, m.a, m.b))
    return out


def _full(p: Paper) -> bool:
    return bool(p.text) and p.access != "snippet only"


def to_json(r: Result, s: Summary) -> dict:
    return {
        "title": r.ms.title, "overlap_percent": round(s.overall, 1), "needs_attention_percent": round(s.attention, 1) if s.judge else None, "own_uncited_percent": round(s.uncited_own, 1) if s.judge and r.ms.references else None, "judge": s.judge or s.judge_note or None,
        "words": s.words, "matched_words": s.matched,
        "sources": [{
            "n": it.n, "title": it.paper.title, "authors": it.paper.authors, "year": it.paper.year, "link": it.paper.link,
            "percent": round(100 * len(it.own) / s.words, 2), "in_reference_list": it.cited, "shared_author": it.same_author,
            "compared_with": it.paper.access,
            "matches": [{"manuscript": a, "source": b, "words": k, **_said(s, (it.n, x, y))} for x, y, a, b, k in pairs(r, it)],
        } for it in s.items],
        "possible_rewording": [{"source": it.n, "score": round(m.total, 3), "manuscript": r.ms.body[m.a: m.b], "text": it.paper.text[m.s: m.e], **_said(s, ("rw", m.a, m.b))} for m, it in s.reworded],
        "search": {"actions": len(r.steps), "queries": len(r.queries), "papers_compared": sum(_full(p) for p in r.opened), "snippets_compared": sum(bool(p.text) and not _full(p) for p in r.opened),
                   "papers_not_available": [p.title for p in r.opened if not p.text], "passages_not_searched": r.unprobed,
                   "stopped": r.status, "seconds": round(r.seconds), "problems": r.problems,
                   "earlier_versions_excluded": [p.title for p in r.own]},
        "other_copies_of_manuscript": [{"title": p.title, "link": p.link, "share": round(x, 2)} for p, x in r.copies],
        "links_to_check": [{"title": p.title, "link": p.link, "why": p.note or p.access} for p in r.links],
    }


HOSTS = {"openalex": "OpenAlex", "semanticscholar": "Semantic Scholar", "ncbi.nlm": "PubMed Central", "ebi.ac.uk": "Europe PMC",
         "arxiv": "arXiv", "crossref": "Crossref", "infini-gram": "Open web index", "archives-ouvertes": "HAL", "core.ac.uk": "CORE",
         "adsabs": "NASA ADS", "exa.ai": "Exa", "parallel.ai": "Parallel"}

def _said(s: Summary, key: Tuple) -> dict:
    m = s.judged.get(key)
    return {"label": LABELS[m.label][0], "needs_attention": m.attention, "why": m.why} if m and m.label else {}


CSS = """
.pt{font:15px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#1c2430;background:#fff;max-width:1060px;margin:0 auto;padding:20px;border-radius:8px}
.pt *{box-sizing:border-box}.pt a{color:#1f5fa8}.pt h1{font-size:22px;line-height:1.3;margin:0 0 4px;color:#1c2430}.pt h2{font-size:17px;margin:30px 0 8px;color:#1c2430}
.pt p{color:#1c2430}.pt .m{color:#5a6675;font-size:13.5px}.pt .big{display:flex;gap:28px;flex-wrap:wrap;margin:16px 0;padding:14px 0;border-top:1px solid #dfe4ea;border-bottom:1px solid #dfe4ea}
.pt .big b{display:block;font-size:30px;line-height:1.15;font-variant-numeric:tabular-nums;color:#1c2430}.pt .big span{color:#5a6675;font-size:13.5px}
.pt .note{background:#f3f5f8;padding:10px 14px;border-radius:6px;font-size:14px;margin:10px 0;color:#1c2430}
.pt details{border-top:1px solid #dfe4ea;padding:10px 0}.pt summary{cursor:pointer;color:#1c2430}.pt .n{display:inline-block;min-width:22px;text-align:center;border-radius:4px;color:#fff;font-size:12px;font-weight:600;padding:1px 5px;margin-right:6px}
.pt .tag{font-size:12px;border:1px solid #b9c2cd;border-radius:4px;padding:0 6px;margin-left:6px;color:#3c4754;white-space:nowrap}.pt .pc{float:right;font-variant-numeric:tabular-nums;font-weight:600}
.pt .two{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:10px 0;font-size:14px}.pt .two div{background:#f8f9fb;border-radius:6px;padding:10px 12px;overflow-wrap:anywhere;color:#1c2430}.pt .two small{display:block;color:#5a6675;margin-bottom:4px}
.pt .body{white-space:pre-wrap;font:15px/1.75 Georgia,serif;overflow-wrap:anywhere;color:#1c2430}.pt mark{color:inherit;padding:1px 0;border-bottom:2px solid}.pt .rw{background:none;border-bottom:2px dotted}
.pt sup{font:600 10px system-ui;margin-left:1px}.pt .v{font-size:14px;margin:12px 0 0;color:#1c2430}.pt .v b{padding:1px 7px;border-radius:4px;margin-right:6px;background:#e6eaef;color:#2b3542}.pt .v.att b{background:#fbe3df;color:#8c1d10}@media(max-width:640px){.pt .two{grid-template-columns:1fr}.pt{padding:12px}}
"""


def to_html(r: Result, s: Summary, full: bool = True) -> str:
    E = html.escape
    col = lambda n: COLORS[(n - 1) % len(COLORS)]
    opened, partly = sum(_full(p) for p in r.opened), sum(bool(p.text) and not _full(p) for p in r.opened)
    rw = sum(1 for m in s.judged.values() if m.label == "uncredited_rewording") if s.judge else len(s.reworded)
    o = [f"<style>{CSS}</style><div class='pt'><h1>{E(r.ms.title)}</h1><div class='m'>Similarity report · {s.words:,} words compared, reference list, citations, quoted text and standard statements left out</div>"]
    o.append(f"<div class='big'><div><b>{s.overall:.1f}%</b><span>of words match a paper the agent found</span></div>"
             + (f"<div><b>{s.attention:.1f}%</b><span>may be copied from others, in the judge's view</span></div>" if s.judge else "")
             + (f"<div><b>{s.uncited_own:.1f}%</b><span>the authors' own earlier work, not cited</span></div>" if s.judge and r.ms.references and (r.names or any(i.same_author for i in s.items)) else "")
             + f"<div><b>{sum(bool(i.own) for i in s.items)}</b><span>sources with matching text</span></div>"
             f"<div><b>{rw}</b><span>passages {'reworded without credit' if s.judge else 'that may be reworded'}</span></div><div><b>{opened}</b><span>papers compared in full{f', and {partly} from a snippet' if partly else ''}</span></div></div>")
    o.append("<div class='note'>This shows overlap, not misconduct. The percentage covers only the papers the agent found and could open; "
             "it is not an iThenticate score, and a low figure does not prove originality.</div>")
    if s.judge:
        by: Dict[str, List[int]] = {}
        for m in s.judged.values():
            if m.kind == "exact" and m.label:
                by.setdefault(m.label, []).append(m.words)
        o.append("<div class='note'><b>How the matching words divide.</b> " + (" · ".join(f"{LABELS[k][0]}: {100 * sum(v) / s.words:.1f}%" for k, v in sorted(by.items(), key=lambda x: (not LABELS[x[0]][1], -sum(x[1])))) or "No matching text.")
                 + f"<br>These labels come from a language model ({E(s.judge.split('/')[-1])}) and simple citation checks. They can be wrong. The first figure never depends on them.</div>")
    elif s.judge_note:
        o.append(f"<div class='note'><b>The judge did not run.</b> {E(s.judge_note)} All matches are shown without labels.</div>")
    if s.judge and r.ms.references and s.uncited_own >= 5:
        top = sorted((i for i in s.items if i.same_author and not i.cited and i.own), key=lambda i: -len(i.own))
        top = [i for i in top if len(i.own) >= max(0.02 * s.words, 0.2 * len(top[0].own))][:3]
        o.append("<div class='note'><b>Reuse of the authors' own work.</b> Most of it is from " + ", ".join(f"“{E(i.paper.title)}”" for i in top)
                 + (", which is" if len(top) == 1 else ", which are") + " not in the reference list as far as this check can tell. Many journals expect earlier work to be cited and reused text to be declared.</div>")
    lim = []
    if r.unprobed:
        lim.append(f"{r.unprobed} passages were never searched because the search limit was reached. Run a deeper check to cover them.")
    if r.status == "TIME LIMIT":
        lim.append("The check stopped at its time limit.")
    bad = sorted({n for p in r.problems for k, n in HOSTS.items() if k in p})
    if bad:
        share = {n: next(((m, t) for h, (m, t) in r.missed.items() if k in h and t), None) for k, n in HOSTS.items()}
        lim.append("Some search requests got no answer, so papers from these services may be missing: "
                   + ", ".join(n + (f" ({share[n][0]} of {share[n][1]} requests)" if share.get(n) else "") for n in bad) + ".")
    if r.own:
        lim.append("Left out as versions of this manuscript: " + "; ".join(E(p.title) for p in r.own) + ".")
    if lim:
        o.append("<div class='note'><b>Limits of this run.</b> " + " ".join(lim) + "</div>")
    for p, share in r.copies:
        name = E(p.title) if not p.link else f"<a target=_blank rel=noopener href='{E(p.link, True)}'>{E(p.title)}</a>"
        o.append(f"<div class='note'><b>Another copy of this manuscript exists.</b> {name} contains {100 * share:.0f}% of its words. It is not counted in the percentage. "
                 "If it isn't your own earlier version, look at it first.</div>")
    ex = [i for i in s.items if i.own]
    o.append("<h2>Sources with matching text</h2>")
    if not ex:
        o.append("<p>No matching text was found in the papers compared.</p>")
    head = lambda it: (f"<span class='n' style='background:{col(it.n)}'>{it.n}</span><b>{E(it.paper.title)}</b>"
                       + (f"<span class='tag'>in your reference list</span>" if it.cited else "<span class='tag'>not in your reference list</span>" if r.ms.references else "")
                       + ("<span class='tag'>shares an author</span>" if it.same_author else "")
                       + (f"<span class='tag'>{it.paper.kind}</span>" if it.paper.kind != "paper" else "")
                       + ("<span class='tag'>only a snippet was available</span>" if it.paper.access == "snippet only" else ""))
    ref = lambda it: f"<div class='m'>{E(it.paper.authors[:160])}{' · ' + E(it.paper.year) if it.paper.year else ''}{' · <a target=_blank rel=noopener href=' + chr(34) + E(it.paper.link, True) + chr(34) + '>open paper</a>' if it.paper.link else ''}</div>"
    def said(key) -> str:
        m = s.judged.get(key)
        return f"<div class='v{' att' if m.attention else ''}'><b>{LABELS[m.label][0]}</b>{E(m.why)}</div>" if m and m.label else ""

    heavy = lambda it: sum(m.words for k, m in s.judged.items() if k[0] == it.n and m.attention)
    for it in sorted(ex, key=lambda it: (-heavy(it), it.n)) if s.judge else ex:
        o.append(f"<details{' open' if (heavy(it) >= 25 if s.judge else it.n <= 3) else ''}><summary><span class='pc'>{100 * len(it.own) / s.words:.1f}%</span>{head(it)}</summary>{ref(it)}")
        for x, y, a, b, k in pairs(r, it):
            o.append(said((it.n, x, y)) + f"<div class='two'><div><small>Manuscript · {k} matching words</small>{E(a)}</div><div><small>Source</small>{E(b)}</div></div>")
        o.append("</details>")
    if s.reworded:
        o.append("<h2>Passages with similar meaning</h2><p class='m'>The meaning is close but the words differ. These are not counted in the percentage. Read both sides before drawing a conclusion.</p>")
        att = lambda m: bool(s.judged.get(("rw", m.a, m.b)) and s.judged[("rw", m.a, m.b)].attention)
        for m, it in sorted(s.reworded, key=lambda x: (not att(x[0]), -x[0].total)):
            o.append(f"<details{' open' if att(m) or not s.judge else ''}><summary>{head(it)}</summary>{ref(it)}{said(("rw", m.a, m.b))}<div class='two'><div><small>Manuscript</small>{E(r.ms.body[m.a:m.b])}</div><div><small>Source</small>{E(it.paper.text[m.s:m.e])}</div></div></details>")
    if r.links:
        o.append("<h2>Pages to check yourself</h2><p class='m'>Search pointed to these, but they could not be opened automatically.</p><ul>" + "".join(
            f"<li><a target=_blank rel=noopener href='{E(p.link, True)}'>{E(p.title)}</a> <span class='m'>{E(p.note or p.access)}</span></li>" for p in r.links[:40]) + "</ul>")
    if full:
        o.append("<h2>Manuscript</h2><div class='body'>" + _marked(r, s, col) + "</div>")
    o.append(f"<h2>What the agent did</h2><p class='m'>{len(r.steps)} actions, {len(r.queries)} search requests, {r.seconds:.0f} seconds. Stopped because: {E(_why(r.status))}.</p>")
    o.append("<details><summary>Actions in order</summary><ol>" + "".join(f"<li>{E(x.note)}</li>" for x in r.steps) + "</ol></details>")
    o.append("<details><summary>Exactly what was sent to search services</summary><ol>" + "".join(f"<li><b>{E(a)}</b>: {E(q)}</li>" for a, q in r.queries) + "</ol></details>")
    o.append("<details><summary>Papers compared</summary><ol>" + "".join(
        f"<li>{('<a target=_blank rel=noopener href=' + chr(34) + E(p.link, True) + chr(34) + '>' + E(p.title) + '</a>') if p.link else E(p.title)}{'' if p.access == 'full text' else ' (' + E(p.access) + ')'}</li>" for p in r.opened) + "</ol></details></div>")
    return "".join(o)


def _why(s: str) -> str:
    return {"BUDGET_EXHAUSTED": "the search limit was reached", "STALLED": "no remaining search was worth its cost",
            "SWEEP DONE": "a quick check stops after one pass over the manuscript", "BLOCKED": "nothing was left to search", "SUCCESS": "every section was traced to a source", "TIME LIMIT": "the time limit was reached"}.get(s, s.lower())


def _marked(r: Result, s: Summary, col) -> str:
    """Manuscript text with exact matches underlined in the source's colour and reworded passages dotted."""
    ms, E, out, pos = r.ms, html.escape, [], 0
    runs: List[Tuple[int, int, int, str]] = []
    toks = sorted(s.owner)
    i = 0
    while i < len(toks):
        j = i
        while j + 1 < len(toks) and toks[j + 1] - toks[j] <= 1 and s.owner[toks[j + 1]] == s.owner[toks[i]]:
            j += 1
        runs.append((ms.tokens[toks[i]].s, ms.tokens[toks[j]].e, s.owner[toks[i]], ""))
        i = j + 1
    for m, it in s.reworded:
        if not any(a < m.b and m.a < b for a, b, _, _ in runs):
            runs.append((m.a, m.b, it.n, "rw"))
    for a, b, n, c in sorted(runs):
        if a < pos:
            continue
        c_ = col(n)
        style = f"border-color:{c_}" + ("" if c else f";background:{c_}1f")
        out += [E(ms.body[pos:a]), f"<mark class='{c}' style='{style}'>{E(ms.body[a:b])}<sup style='color:{c_}'>{n}</sup></mark>"]
        pos = b
    return "".join(out) + E(ms.body[pos:])


def page(r: Result, s: Summary) -> str:
    return f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>{html.escape(r.ms.title)} - similarity report</title></head><body style='margin:0;background:#fff'>{to_html(r, s)}</body></html>"
