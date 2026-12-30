"""Reading a manuscript and cutting it into passages. All offsets are character offsets in ``Manuscript.body``."""
from __future__ import annotations

import math
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Sequence, Tuple

from wordfreq import zipf_frequency

WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)?")
_ABBR = re.compile(r"\b(?:e\.g|i\.e|et al|Fig|Figs|Eq|Eqs|Ref|Refs|Sec|Tab|vs|cf|Dr|Prof|No|approx|resp)\.$", re.I)
_REFS = re.compile(r"(?:^|\n)[ \t#*]*(?:\d+\.?|[IVX]+\.)?[ \t]*(?:references?(?: and notes| cited)?|reference list|list of references|notes and references|bibliography|"
                   r"(?:selected |cited )?literature(?: cited)?|works (?:cited|consulted)|sources(?: cited| consulted)?)[ \t*]*:?[ \t]*(?=\n)", re.I)
_CITE = re.compile(r"[(\[][^()\[\]]{4,900}[)\]]")
_NAME_YEAR = re.compile(r"(?:\b(?:van|von|de|der|den|la|le|al)\s+)*[A-Z][\w'’\-]+(?:(?:\s*,\s*|\s+and\s+|\s*&\s*|\s+)(?:(?:van|von|de|der|den|la|le)\s+)*[A-Z][\w'’\-]+)*(?:\s+et\s+al\.?)?\s*[,;]?\s*\(?(?:19|20)\d\d[a-z]?(?:\s*,\s*(?:19|20)\d\d[a-z]?)*")


# Statements journals ask every author to print. They match thousands of papers and mean nothing.
STANDARD = re.compile(
    r"all authors (?:listed )?(?:have )?(?:made a substantial|read and (?:approved|agreed)|contributed to the article)|approved it for publication|"
    r"conducted in the absence of any commercial or financial|potential conflicts? of interest|declare(?:s)? (?:that they have )?no (?:known )?(?:competing|conflicts?)|"
    r"claims expressed in this article|not necessarily represent those of|remains neutral with regard to jurisdictional|"
    r"creative commons|permits unrestricted use|further inquiries can be directed|original contributions presented in the study|"
    r"declaration of helsinki|written informed consent|(?:approved|reviewed) by the (?:institutional|local|research)?\s*(?:ethics|review)|"
    r"funders? had no role|views and opinions expressed are|supplementary material for this article", re.I)


PUBLISHER = re.compile(r"permission to make digital or hard copies|personal use of this material is permitted|republish, to post on servers|copies bear this notice|authors[’'] address(?:es)?:", re.I)


def standard(text: str) -> bool:
    n = len(text.split())
    return bool(STANDARD.search(text)) and n < 70 or bool(PUBLISHER.search(text[:80])) and n < 140


def author_names(front: str) -> List[str]:
    """Full names of the manuscript's authors that its own e-mail addresses confirm (angshul@... -> Angshul Majumdar)."""
    mails = [re.sub(r"[^a-z]", "", x.lower()) for x in re.findall(r"([\w.+\-]+)@[\w\-]+\.", front)]
    out = []
    for m in re.finditer(r"(?=\b([A-Z][A-Za-zÀ-ÿ'’\-]{2,})\s+(?:[A-Z]\.?\s+)?([A-Z][A-Za-zÀ-ÿ'’\-]{2,})\b)", front):
        a, b = m.group(1), m.group(2)
        if any(len(w) > 3 and w.lower() in x for w in (a, b) for x in mails) and not PLACE.search(f"{a} {b}") and f"{a} {b}".title() not in out:
            out.append(f"{a} {b}".title())
    return out[:12]


PLACE = re.compile(r"\b(?:universit|institut|department|school|college|laborator|cent(?:er|re)|research|technolog|email|address|authors?|corresponding|india|delhi)", re.I)


def names_in(text: str, names: Sequence[str]) -> bool:
    """Does the opening of a page or paper name one of these people in full?"""
    head = text[:2500]
    for n in names:
        a, b = (re.escape(x) for x in (n.split()[0], n.split()[-1]))
        if re.search(rf"\b{a}\s+(?:[A-Z]\.?\s+)?{b}(?:[a-e∗*†‡,\d]|\b)|\b{b},\s*{a}\b", head, re.I):
            return True
    return False


def zipf(w: str) -> float:
    return zipf_frequency(w, "en")


@dataclass(frozen=True)
class Token:
    w: str
    s: int
    e: int


def tokenize(text: str) -> List[Token]:
    return [Token(m.group().lower().replace("’", "'"), m.start(), m.end()) for m in WORD.finditer(text)]


@dataclass
class Passage:
    i: int
    s: int
    e: int
    t0: int  # first token
    t1: int  # one past the last token
    risk: float
    text: str


@dataclass
class Manuscript:
    title: str
    front: str  # everything before the abstract (authors, affiliations)
    body: str
    references: List[str]
    tokens: List[Token] = field(default_factory=list)
    passages: List[Passage] = field(default_factory=list)
    quoted: List[Tuple[int, int]] = field(default_factory=list)  # character spans inside quotation marks
    cites: List[Tuple[int, int]] = field(default_factory=list)  # citation strings such as "(Donoho, 2006; Tao, 2006)"


# ------------------------------------------------------------------ reading
_pdfium = threading.Lock()  # PDFium crashes the process when used from two threads


def _pdf(data) -> Tuple[str, str]:
    with _pdfium:
        return _pdf_unlocked(data)


def _pdf_unlocked(data) -> Tuple[str, str]:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(data)
    try:
        pages = [p.get_textpage().get_text_range() for p in doc]
        meta = (doc.get_metadata_dict().get("Title") or "").strip()
    finally:
        doc.close()
    pages = [p.replace("\r\n", "\n").replace("\r", "\n") for p in pages]
    # running headers and footers: short lines repeated on many pages
    count = {}
    key = lambda l: re.sub(r"\d+", "#", l.strip())
    for p in pages:
        for l in {key(l) for l in p.split("\n") if 0 < len(l.strip()) < 120}:
            count[l] = count.get(l, 0) + 1
    limit = max(3, 0.4 * len(pages))
    pages = ["\n".join(l for l in p.split("\n") if count.get(key(l), 0) < limit) for p in pages]
    return "\n".join(pages), meta


def pdf_text(data) -> str:
    return _clean(_pdf(data)[0])


def _tex(t: str) -> Tuple[str, str]:
    t = re.sub(r"(?<!\\)%.*", "", t)
    m = re.search(r"\\title(?:\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}", t)
    title = re.sub(r"\\[a-zA-Z]+\*?|[{}]", " ", m.group(1)).strip() if m else ""
    bib = re.search(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", t, re.S)
    refs = re.sub(r"\\bibitem(?:\[[^\]]*\])?\{[^}]*\}", "\n[1] ", re.sub(r"\\(?:begin|end)\{thebibliography\}(?:\{[^}]*\})?", "", bib.group())) if bib else ""
    t = t[: bib.start()] if bib else t
    b = t.find("\\begin{document}")
    t = t[b + 16 :] if b >= 0 else t
    t = re.sub(r"\\begin\{(equation|align|gather|multline|eqnarray|table|tabular|figure|algorithm)\*?\}.*?\\end\{\1\*?\}", " ", t, flags=re.S)
    t = re.sub(r"\$\$.*?\$\$|\\\[.*?\\\]", " ", t, flags=re.S)
    t = re.sub(r"\$[^$]*\$", " ", t)
    t = re.sub(r"\\begin\{abstract\}", "\nAbstract\n", t)
    t = re.sub(r"\\(?:cite[a-z]*|ref|eqref|label|includegraphics|bibliographystyle|bibliography|usepackage)\*?(?:\[[^\]]*\])*\{[^}]*\}", " ", t)
    t = re.sub(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?", "\n", t)
    t = t.replace("``", "“").replace("''", "”")
    t = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", t)
    t = re.sub(r"[{}~\\]", " ", t)
    if refs:
        t += "\nReferences\n" + re.sub(r"\\[a-zA-Z]+\*?|[{}~]", " ", refs)
    return t, title


def _docx(path) -> Tuple[str, str]:
    import docx

    d = docx.Document(str(path))
    title = next((p.text for p in d.paragraphs if p.style and p.style.name == "Title" and p.text.strip()), "")
    return "\n\n".join(p.text for p in d.paragraphs), title or (d.core_properties.title or "")


def _clean(t: str) -> str:
    t = unicodedata.normalize("NFKC", t).replace("\u00ad", "").replace("\ufffe", "-\n").replace("\x02", "-\n")
    t = re.sub(r"(?<=[a-z])[-\u2010]\s*\n\s*(?=[a-z])", "", t)  # words hyphenated across lines
    return re.sub(r"[ \t]+", " ", t)


def read(path: str) -> Manuscript:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".pdf":
        raw, title = _pdf(p.read_bytes())
    elif ext == ".docx":
        raw, title = _docx(p)
    elif ext == ".tex":
        raw, title = _tex(p.read_text(encoding="utf-8", errors="replace"))
    elif ext in (".txt", ".md"):
        raw, title = p.read_text(encoding="utf-8", errors="replace"), ""
    else:
        raise ValueError(f"Unsupported file type {ext or '(none)'}: use PDF, DOCX, TEX, TXT or MD.")
    return from_text(raw, title)


def from_text(raw: str, title: str = "") -> Manuscript:
    raw = _clean(raw)
    lines = [l.strip() for l in raw.split("\n") if l.strip()]
    if len(title.split()) < 3 or re.search(r"\.(docx?|tex|pdf|dvi)$|^microsoft word|^untitled", title, re.I):
        title = next((l.lstrip("# ") for l in lines[:15] if 4 <= len(l.split()) <= 30), lines[0] if lines else "")
    refs: List[str] = []
    marks = [m for m in _REFS.finditer(raw) if m.start() > 0.3 * len(raw)]
    tail = ""
    if marks:
        m = marks[-1]
        after, raw = raw[m.end():], raw[: m.start()]
        x = re.search(r"\n[ \t]*(?:appendix|appendices|supplementary materials?|supporting information)\b[^\n]{0,80}\n", after, re.I)
        if x:  # an appendix after the references is manuscript text too
            after, tail = after[: x.start()], "\n" + after[x.start():]
        refs = _split_refs(after)
    elif (cut := _bare_refs(raw)) >= 0:
        refs, raw = _split_refs(raw[cut:]), raw[:cut]
    front = ""
    a = re.search(r"\babstract\b", raw[:6000], re.I)
    if a:
        front, raw = raw[: a.start()], raw[a.end():]
    else:
        front = raw[:1500]
    body = re.sub(r"\s+", " ", raw + tail).strip()
    ms = Manuscript(" ".join(title.split()), front, body, refs)
    ms.tokens = tokenize(body)
    ms.quoted = [(m.start(), m.end()) for m in re.finditer(r"“[^”]{20,1500}”|\"[^\"]{20,1500}\"", body)]
    ms.cites = citation_strings(body)
    ms.passages = passages(body, ms.tokens)
    return ms


def citation_strings(body: str) -> List[Tuple[int, int]]:
    """Bracketed groups that hold only authors and years. Two papers citing the same work are not copying."""
    out = []
    for m in _CITE.finditer(body):
        inner = m.group()[1:-1]
        rest, n = _NAME_YEAR.subn(" ", inner)
        if n and len(re.findall(r"[A-Za-z]{2,}", rest)) <= 2 + n // 2:
            out.append(m.span())
    return out


def _bare_refs(raw: str) -> int:
    """Where a reference list without a usable heading starts, or -1."""
    least = int(0.4 * len(raw))
    # numbered entries 1, 2, 3 ... running to the end
    for pat in (r"\n[ \t]*\[(\d{1,3})\][ \t]", r"\n[ \t]*(\d{1,3})\.[ \t]"):
        marks = [(int(m.group(1)), m.start()) for m in re.finditer(pat, raw) if m.start() > least]
        for i in range(len(marks) - 1, -1, -1):
            if marks[i][0] != 1:
                continue
            seq = [marks[i][1]]
            for n, at in marks[i + 1:]:
                if n == len(seq) + 1:
                    seq.append(at)
            ends = seq[1:] + [len(raw)]
            entries = [raw[x:y] for x, y in zip(seq, ends)]
            if len(seq) >= 5 and sum(bool(re.search(r"\b(?:19|20)\d\d", e)) for e in entries) >= 0.7 * len(entries) and sorted(map(len, entries))[len(entries) // 2] < 450:
                return seq[0]
    # one entry per line, each with an author-like start and a year
    lines, at, start, n = raw.split("\n"), len(raw), -1, 0
    for l in reversed(lines):
        at -= len(l) + 1
        t = l.strip()
        if not t:
            continue
        if at < least or not (30 < len(t) < 500 and re.match(r"[A-Z][\w'’\-]+,? ", t) and re.search(r"\b(?:19|20)\d\d[a-z]?\b", t) and re.search(r"\b[A-Z]\.|et al", t)):
            break
        start, n = at + 1, n + 1
    return start if n >= 5 else -1


def _split_refs(t: str) -> List[str]:
    """Try the usual list styles and keep the one that yields the most entries containing a year."""
    t, best = "\n" + t.strip(), []
    for pat in (r"\n\s*(?=\[\d+\])", r"\n\s*(?=\d{1,3}\.\s)", r"\n\s*\n", r"\n(?=[A-Z][\w'’\-]+,? (?:[A-Z]\.|[A-Z][a-z]+))"):
        parts = [" ".join(x.split()) for x in re.split(pat, t)]
        parts = [x for x in parts if 30 < len(x) < 900 and re.search(r"\b(?:19|20)\d\d", x)]
        if len(parts) > len(best) * 1.2:
            best = parts
    return best


# ----------------------------------------------------------------- passages
def sentences(text: str) -> List[Tuple[int, int]]:
    out, s = [], 0
    for m in re.finditer(r"[.!?][”\"')\]]*\s+(?=[A-Z0-9“\"(\[])", text):
        if _ABBR.search(text[max(0, m.start() - 12): m.start() + 1]):
            continue
        out.append((s, m.end()))
        s = m.end()
    if s < len(text):
        out.append((s, len(text)))
    return out


def passages(body: str, tokens: List[Token], target: int = 42) -> List[Passage]:
    """Consecutive sentences packed to about ``target`` words."""
    import bisect

    starts = [t.s for t in tokens]
    spans, cur, n = [], None, 0
    for s, e in sentences(body):
        k = bisect.bisect_left(starts, e) - bisect.bisect_left(starts, s)
        cur = (cur[0], e) if cur else (s, e)
        n += k
        if n >= target:
            spans.append(cur)
            cur, n = None, 0
    if cur:
        spans.append(cur)
    out = []
    for s, e in spans:
        t0, t1 = bisect.bisect_left(starts, s), bisect.bisect_left(starts, e)
        if t1 - t0 < 15:
            continue
        risk = 0.0 if standard(body[s:e]) else _risk(tokens[t0:t1])  # journal statements are not worth searching
        out.append(Passage(len(out), s, e, t0, t1, risk, body[s:e]))
    return out


def _risk(toks: List[Token]) -> float:
    """Words that are real prose. Tables, equations and number runs score near zero."""
    prose = [t for t in toks if t.w.isalpha() and len(t.w) > 1 and zipf(t.w) > 0]
    frac = len(prose) / len(toks)
    func = sum(zipf(t.w) >= 5.5 for t in prose) / len(toks)  # prose has function words, tables do not
    return len(toks) * max(0.0, min(1.0, (frac - 0.5) / 0.35)) * min(1.0, func / 0.2)


# ------------------------------------------------------------------ queries
def phrases(ms: Manuscript, p: Passage, k: int, length: int = 8, skip: int = 0) -> List[str]:
    """The k most distinctive non-overlapping word windows of a passage (after the first ``skip``).

    A good window mixes rare content words with function words: a run of pure jargon
    is a term of art that many papers share; a run with glue words is somebody's sentence.
    """
    toks = ms.tokens[p.t0: p.t1]
    cand = []
    for i in range(len(toks) - length + 1):
        win = toks[i: i + length]
        raw = ms.body[win[0].s: win[-1].e]
        if re.search(r"[.;:!?()\[\]=<>/\\]|\d", raw):
            continue
        z = [zipf(t.w) for t in win]
        content = [x for x in z if x < 5.2]
        glue = length - len(content)
        if len(content) < 3 or glue < (2 if length >= 8 else 1) or min(z) == 0 and len(content) < 4:
            continue
        cand.append((sum(max(0.0, 6.5 - x) for x in content), i, raw))
    cand.sort(key=lambda c: (-c[0], c[1]))
    out, used = [], []
    for score, i, raw in cand:
        if all(abs(i - j) >= length for j in used):
            used.append(i)
            out.append(re.sub(r"[^\w\s\-']", " ", raw))
        if len(out) >= k + skip:
            break
    return [" ".join(x.split()) for x in out[skip: skip + k]]


def spread(ms: Manuscript, p: Passage, k: int, length: int) -> List[str]:
    """The best phrase from each of k equal stretches of a passage: copied text rarely lines up with our passages."""
    n, out = max(1, (p.t1 - p.t0) // k), []
    for j in range(k):
        t0 = p.t0 + j * n
        out += phrases(ms, Passage(p.i, p.s, p.e, t0, p.t1 if j == k - 1 else t0 + n, p.risk, p.text), 1, length)
    return out


def raw_phrases(ms: Manuscript, p: Passage, k: int, length: int = 7) -> List[str]:
    """Like ``phrases`` but exactly as written, for engines that match capitals and punctuation. Spread over the passage."""
    toks, cand = ms.tokens[p.t0: p.t1], []
    for i in range(len(toks) - length + 1):
        win = toks[i: i + length]
        raw = ms.body[win[0].s: win[-1].e]
        if re.search(r"[^A-Za-z ,'\-]", raw):
            continue
        c = [6.5 - zipf(t.w) for t in win if zipf(t.w) < 5.2]
        if len(c) >= 3 and length - len(c) >= 1:
            cand.append((sum(max(0.0, x) for x in c), i, raw))
    out: List[str] = []
    n = max(1, len(toks) // k)
    for j in range(k):  # the best window in each stretch of the passage
        part = [c for c in cand if j * n <= c[1] < (j + 1) * n]
        if part:
            out.append(max(part)[2])
    return out


def keywords(ms: Manuscript, p: Passage, k: int = 5, skip: int = 0) -> List[str]:
    """Rarest technical words of a passage: they survive paraphrasing."""
    tf = {}
    for t in ms.tokens[p.t0: p.t1]:
        if t.w.isalpha() and len(t.w) > 3 and zipf(t.w) < 4.6:
            tf[t.w] = tf.get(t.w, 0) + 1
    # words unknown to the frequency list are often OCR debris or symbols: keep them only if repeated in the paper
    if tf:
        whole = {}
        for t in ms.tokens:
            whole[t.w] = whole.get(t.w, 0) + 1
        tf = {w: n for w, n in tf.items() if zipf(w) > 0 or whole[w] >= 3}
    order = sorted(tf, key=lambda w: -(6.5 - zipf(w)) * (1 + 0.5 * math.log(tf[w])))
    seen, out = set(), []
    for w in order:
        stem = w[:6]
        if stem not in seen:
            seen.add(stem)
            out.append(w)
    return out[skip: skip + k]
