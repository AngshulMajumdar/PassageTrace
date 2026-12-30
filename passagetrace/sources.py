"""Live paper search and full-text download. Free APIs only; keys are optional and read from the environment.

    Open web index    exact phrases over 3.4 billion documents (arXiv, 40M papers, web crawls), up to 2022-23, no key
    Exa, Parallel     search of the live web by meaning, no account needed (small anonymous allowance; EXA_API_KEY and PARALLEL_API_KEY raise it, free, no card)
    HAL               exact phrases over full text, no key
    CORE              titles and abstracts across university repositories; CORE_API_KEY (free) raises a very low limit
    PubMed Central    exact phrases and keywords over open full text, no key (NCBI_API_KEY optional)
    Europe PMC        stands in when PubMed Central fails; citation links
    OpenAlex          exact phrases over full text of all fields; OPENALEX_API_KEY (free) raises the daily allowance
    Semantic Scholar  full-text snippets; S2_API_KEY (free) needed in practice
    arXiv             title/abstract search and PDFs, no key
    Crossref          resolves reference strings to DOIs, no key
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import requests
from lxml import etree
from rapidfuzz import fuzz

from .crawl import UA, Crawler, Refused, link_only, pace
from .text import _clean as pdf_clean
from .text import pdf_text, tokenize

MAX_BYTES = 30_000_000


class SourceError(RuntimeError):
    pass


@dataclass
class Paper:
    title: str
    id: str = ""  # stable key: doi, pmcid, arxiv id ...
    authors: str = ""
    year: str = ""
    doi: str = ""
    pmcid: str = ""
    pmid: str = ""
    arxiv: str = ""
    pdf: str = ""
    url: str = ""
    found_by: str = ""
    snippet: str = ""  # text shown by a search engine; compared when the full text cannot be opened
    text: str = ""
    access: str = ""  # "full text" | "snippet only" | "not available"
    tokens: list = field(default_factory=list)
    kind: str = "paper"  # paper | web page
    corpus: str = ""  # Semantic Scholar number
    core: str = ""  # CORE output number
    note: str = ""  # why a page was not opened

    def __post_init__(self) -> None:
        self.title = re.sub(r"<[^>]+>", "", " ".join((self.title or "").split())).rstrip(".")
        self.doi = (self.doi or "").lower().replace("https://doi.org/", "")
        self.id = self.id or self.doi or self.pmcid or self.arxiv or self.pmid or self.title.lower()[:80]

    @property
    def link(self) -> str:
        if self.pmcid:
            return f"https://pmc.ncbi.nlm.nih.gov/articles/{self.pmcid}/"
        if self.arxiv:
            return f"https://arxiv.org/abs/{self.arxiv}"
        if self.doi:
            return f"https://doi.org/{self.doi}"
        return self.url if self.url.startswith(("https://", "http://")) else ""


def surnames(p: Paper) -> List[Tuple[str, str]]:
    out = []
    for a in p.authors.split(","):
        w = a.strip().rstrip(".").split()
        if len(w) >= 2:
            if re.fullmatch(r"[A-Z]{1,3}", w[-1]):  # "Majumdar A"
                out.append((" ".join(w[:-1]), w[-1][0]))
            else:  # "Angshul Majumdar"
                out.append((w[-1], w[0][0]))
    return out


class Http:
    """One polite client: spacing per host, retries, an optional disk cache, and a log of everything sent out."""

    SPACING = {"export.arxiv.org": 3.1, "eutils.ncbi.nlm.nih.gov": 0.5, "www.ebi.ac.uk": 0.12,
               "api.semanticscholar.org": 1.1, "api.crossref.org": 0.25, "arxiv.org": 15.0,  # arXiv's robots.txt asks for 15 s
               "api.infini-gram.io": 0.45, "api.archives-ouvertes.fr": 0.5, "api.core.ac.uk": 2.0, "api.adsabs.harvard.edu": 0.5}

    def __init__(self, cache: Optional[str] = None, timeout: float = 20) -> None:
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        self.cache, self.timeout = Path(cache) if cache else None, timeout
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)
        self.guard = threading.Lock()
        self.paused: Dict[str, Tuple[float, str]] = {}  # hosts left alone until a time, with the reason
        self.trouble: Dict[str, str] = {}  # every host that failed at least once in this run
        self.fail: Dict[str, int] = {}
        self.ncbi = os.environ.get("NCBI_API_KEY", "")
        self.spacing = dict(self.SPACING, **({"eutils.ncbi.nlm.nih.gov": 0.12} if self.ncbi else {}))
        self.asked: Dict[str, int] = {}  # requests per host, and how many got no answer
        self.missed: Dict[str, int] = {}
        self.direct = 0

    # These allow a few requests per second and count everyone behind one address. A Space shares its address with
    # other Spaces, so a refusal here says little about us and is over in seconds: wait as asked and try again.
    BRIEF = ("eutils.ncbi.nlm.nih.gov", "api.crossref.org", "www.ebi.ac.uk")

    def is_down(self, host: str) -> bool:
        return self.paused.get(host, (0, ""))[0] > time.time()

    ARXIV_DOWNLOADS = 4  # per manuscript, straight from arxiv.org at its requested 15 s spacing

    def arxiv(self, number: str) -> bytes:
        with self.guard:
            if self.direct >= self.ARXIV_DOWNLOADS:
                raise SourceError("arXiv: download allowance used")
            self.direct += 1
        return self.get(f"https://arxiv.org/pdf/{number}", tries=1)

    def get(self, url: str, params: Optional[dict] = None, headers: Optional[dict] = None, tries: int = 3, timeout: Optional[float] = None,
            body: Optional[dict] = None) -> bytes:
        host = urlparse(url).hostname or ""
        if urlparse(url).scheme != "https":
            raise SourceError("only https links are opened")
        secret = ("api_key",)
        if self.ncbi and host == "eutils.ncbi.nlm.nih.gov":
            params = dict(params or {}, api_key=self.ncbi)
        if host in self.BRIEF:
            tries = max(tries, 5)
        name = hashlib.sha1((url + json.dumps({k: v for k, v in (params or {}).items() if k not in secret}, sort_keys=True) + (json.dumps(body, sort_keys=True) if body else "")).encode()).hexdigest()
        if self.cache and (self.cache / name).exists():
            return (self.cache / name).read_bytes()
        if self.is_down(host):
            with self.guard:
                self.asked[host] = self.asked.get(host, 0) + 1
                self.missed[host] = self.missed.get(host, 0) + 1
            raise SourceError(f"{host}: {self.paused[host][1]}")
        with self.guard:
            self.asked[host] = self.asked.get(host, 0) + 1
        why = ""
        for k in range(tries):
            pace(host, self.spacing.get(host, 0.1))
            try:
                r = self.s.request("POST" if body else "GET", url, params=params, json=body, headers=headers, timeout=timeout or self.timeout, stream=True)
                if r.status_code == 200:
                    buf = bytearray()
                    for chunk in r.iter_content(65536):
                        buf += chunk
                        if len(buf) > MAX_BYTES:
                            raise SourceError("file too large")
                    if self.cache:
                        (self.cache / name).write_bytes(bytes(buf))
                    self.fail[host] = 0
                    return bytes(buf)
                why, after = f"HTTP {r.status_code}", r.headers.get("retry-after", "")
                if r.status_code == 429 and host in self.BRIEF and k + 1 < tries:
                    time.sleep(min(10.0, float(after) if after.isdigit() else 2.0) + random.random())
                    continue
                if r.status_code == 403 and host == "api.infini-gram.io":
                    time.sleep(5 * (k + 1))  # this service answers 403 when asked too quickly
                elif r.status_code not in (408, 429, 500, 502, 503, 504) or (host == "api.core.ac.uk" and r.status_code == 429):
                    break
            except requests.RequestException as e:
                why = type(e).__name__
            if k + 1 < tries:
                time.sleep(1.5 * (k + 1))
        if why in ("HTTP 404", "HTTP 410"):  # an answer: this host does not have that paper
            raise SourceError(f"{host}: {why}")
        n = self.fail[host] = self.fail.get(host, 0) + 1
        with self.guard:
            self.missed[host] = self.missed.get(host, 0) + 1
        limited = why == "HTTP 429"
        self.trouble[host] = "rate limited" if limited else f"failed ({why})"
        if limited or (n >= 3 and not why.startswith("HTTP 4")):  # back off, then try again later in the run
            self.paused[host] = (time.time() + (600 if limited and host == "api.core.ac.uk" else 20 if limited and host in self.BRIEF else 300 if limited else 60), self.trouble[host])
        raise SourceError(f"{host}: {why}")


def groups(ws: Sequence[str]) -> List[List[str]]:
    """Terms, rarest first, cut into 3 + 2 + 3. A paper must contain at least one term of each group.

    Paraphrasing drops some terms, so requiring all of them loses the source; ranking does the rest.
    """
    g = [list(ws[:3]), list(ws[3:5]), list(ws[5:8])]
    return [x for x in g if x]


def _q(phrase: str) -> str:
    return '"' + phrase.replace('"', " ") + '"'


def _t(title: str) -> str:
    return '"' + " ".join(re.sub(r"[^\w\s\-]", " ", title).split()) + '"'


# ---------------------------------------------------------------- engines
class EuropePMC:
    name = "Europe PMC"
    URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    def __init__(self, http: Http) -> None:
        self.http = http

    def query(self, q: str, n: int = 5) -> List[Paper]:
        j = json.loads(self.http.get(self.URL, dict(query=q, format="json", pageSize=n, resultType="lite")))
        out = []
        for x in j.get("resultList", {}).get("result", []):
            out.append(Paper(x.get("title", ""), authors=x.get("authorString", ""), year=str(x.get("pubYear", "")),
                             doi=x.get("doi", ""), pmcid=x.get("pmcid", ""), pmid=x.get("pmid", ""), found_by=self.name))
        return out

    def phrases(self, ps: Sequence[str], n: int = 8) -> List[Paper]:
        return self.query("(" + " OR ".join(map(_q, ps)) + ") AND OPEN_ACCESS:y", n)

    def keywords(self, ws: Sequence[str], n: int = 5) -> List[Paper]:
        return self.query(" AND ".join("(" + " OR ".join(g) + ")" for g in groups(ws)) + " AND OPEN_ACCESS:y", n)

    def dois(self, ds: Sequence[str]) -> List[Paper]:
        return self.query("(" + " OR ".join(f'DOI:"{d}"' for d in ds) + ")", len(ds) + 2)

    def linked(self, p: Paper, ws: Sequence[str], n: int = 5) -> List[Paper]:
        """Papers that cite ``p`` or are cited by it, and that share the given words."""
        if not p.pmid:
            return []
        return self.query(f"(CITES:{p.pmid}_MED OR REFFED_BY:{p.pmid}_MED) AND ({' OR '.join(ws)}) AND OPEN_ACCESS:y", n)


class PMC:
    """NCBI full-text search of PubMed Central's open-access subset."""

    name = "PubMed Central"
    BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    URL = BASE

    def __init__(self, http: Http, backup: Optional[EuropePMC] = None) -> None:
        self.http, self.backup = http, backup

    def _get(self, tool: str, **p) -> dict:
        return json.loads(self.http.get(self.BASE + tool, dict(p, db="pmc", retmode="json"), tries=1, timeout=12))

    def query(self, term: str, n: int) -> List[Paper]:
        ids = self._get("esearch.fcgi", term=term + ' AND "open access"[filter]', retmax=n, sort="relevance")["esearchresult"].get("idlist", [])
        if not ids:
            return []
        r = self._get("esummary.fcgi", id=",".join(ids))["result"]
        out = []
        for i in ids:
            x = r.get(i) or {}
            a = {k["idtype"]: k["value"] for k in x.get("articleids", [])}
            out.append(Paper(x.get("title", ""), authors=", ".join(k["name"] for k in x.get("authors", [])[:8]), year=x.get("pubdate", "")[:4],
                             doi=a.get("doi", ""), pmcid=f"PMC{i}", pmid=a.get("pmid", "").strip("0") and a["pmid"], found_by=self.name))
        return out

    def _or_backup(self, method: str, arg, term: str, n: int) -> List[Paper]:
        try:
            return self.query(term, n)
        except (SourceError, KeyError, ValueError):
            if self.backup is None:
                raise
            return getattr(self.backup, method)(arg, n)

    def phrases(self, ps: Sequence[str], n: int = 8) -> List[Paper]:
        return self._or_backup("phrases", ps, "(" + " OR ".join(f"{_q(p)}[Body - All Words]" for p in ps) + ")", n)

    def keywords(self, ws: Sequence[str], n: int = 8) -> List[Paper]:
        return self._or_backup("keywords", ws, " AND ".join("(" + " OR ".join(f"{w}[Body - All Words]" for w in g) + ")" for g in groups(ws)), n)

    def dois(self, ds: Sequence[str], n: int = 20) -> List[Paper]:
        return self.query("(" + " OR ".join(f'"{d}"[DOI]' for d in ds) + ")", n)


class OpenAlex:
    name = "OpenAlex"
    URL = "https://api.openalex.org/works"

    def __init__(self, http: Http, key: str = "") -> None:
        self.http, self.key = http, key or os.environ.get("OPENALEX_API_KEY", "")

    def _run(self, param: str, q: str, n: int) -> List[Paper]:
        p = {param: q, "per_page": n, "filter": "is_oa:true",
             "select": "id,doi,title,publication_year,authorships,ids,best_oa_location,locations"}
        if self.key:
            p["api_key"] = self.key
        j = json.loads(self.http.get(self.URL, p))
        out = []
        for x in j.get("results", []):
            best = x.get("best_oa_location") or {}
            locs = [best] + (x.get("locations") or [])
            arx = next((m.group(1) for l in locs for m in [re.search(r"arxiv\.org/(?:abs|pdf)/([\w.\-/]+?)(?:v\d+)?(?:\.pdf)?$", l.get("landing_page_url") or l.get("pdf_url") or "")] if m), "")
            pmc = re.search(r"(\d+)/?$", (x.get("ids") or {}).get("pmcid") or "")
            out.append(Paper(x.get("title") or "", doi=x.get("doi") or "", year=str(x.get("publication_year") or ""),
                             authors=", ".join(a["author"]["display_name"] for a in (x.get("authorships") or [])[:8] if a.get("author", {}).get("display_name")),
                             arxiv=arx, pmcid=f"PMC{pmc.group(1)}" if pmc else "",
                             pdf=next((l["pdf_url"] for l in locs if l.get("pdf_url")), ""), url=x.get("id", ""), found_by=self.name))
        return out

    def phrases(self, ps: Sequence[str], n: int = 8) -> List[Paper]:
        return self._run("search.exact", " OR ".join(map(_q, ps)), n)

    def keywords(self, ws: Sequence[str], n: int = 5) -> List[Paper]:
        return self._run("search", " AND ".join("(" + " OR ".join(g) + ")" for g in groups(ws)), n)


class SemanticScholar:
    name = "Semantic Scholar"
    URL = "https://api.semanticscholar.org/graph/v1/snippet/search"

    def __init__(self, http: Http) -> None:
        self.http, self.key = http, os.environ.get("S2_API_KEY", "")

    def keywords(self, ws: Sequence[str], n: int = 5) -> List[Paper]:
        h = {"x-api-key": self.key} if self.key else None
        j = json.loads(self.http.get(self.URL, dict(query=" ".join(ws), limit=n), headers=h, tries=1 if not self.key else 3))
        out = []
        for d in j.get("data", []):
            p, s = d.get("paper") or {}, d.get("snippet") or {}
            au = p.get("authors") or []
            disc = ((p.get("openAccessInfo") or {}).get("disclaimer") or "")
            m = re.search(r"arxiv\.org/abs/([\w.\-/]+?)(?:v\d+)?(?=[,\s]|$)", disc)
            doi = re.search(r"doi\.org/(10\.\d{4,9}/[^\s,]+)", disc)
            cid = str(p.get("corpusId") or "")
            out.append(Paper(p.get("title") or "", id="" if m or doi else f"s2:{cid}", arxiv=m.group(1) if m else "",
                             doi=doi.group(1) if doi else "", snippet=s.get("text") or "", found_by=self.name,
                             authors=", ".join(a if isinstance(a, str) else a.get("name", "") for a in au[:8]),
                             url=f"https://api.semanticscholar.org/CorpusID:{cid}"))
        return out


class Arxiv:
    name = "arXiv"
    URL = "https://export.arxiv.org/api/query"

    def __init__(self, http: Http) -> None:
        self.http = http

    def _run(self, params: dict) -> List[Paper]:
        ns = {"a": "http://www.w3.org/2005/Atom"}
        root = etree.fromstring(self.http.get(self.URL, params, tries=1), _xml())
        out = []
        for e in root.findall("a:entry", ns):
            m = re.search(r"abs/([\w.\-/]+?)(?:v\d+)?$", e.findtext("a:id", "", ns))
            if m:
                out.append(Paper(e.findtext("a:title", "", ns), arxiv=m.group(1), year=e.findtext("a:published", "", ns)[:4],
                                 authors=", ".join(x.findtext("a:name", "", ns) for x in e.findall("a:author", ns)[:8]), found_by=self.name))
        return out

    def keywords(self, ws: Sequence[str], n: int = 5) -> List[Paper]:
        return self._run(dict(search_query=" AND ".join("(" + " OR ".join(f"all:{w}" for w in g) + ")" for g in groups(ws)), sortBy="relevance", max_results=n))

    def titles(self, ts: Sequence[str]) -> List[Paper]:
        return self._run(dict(search_query=" OR ".join(f"ti:{_t(t)}" for t in ts), max_results=3 * len(ts)))

    def ids(self, ids: Sequence[str]) -> List[Paper]:
        return self._run(dict(id_list=",".join(ids), max_results=len(ids)))


class OpenIndex:
    """infini-gram: exact phrases over Dolma v1.7, an open collection of 3.4 billion documents.

    Holds arXiv and about 40M open papers to late 2022, plus web crawls that include university sites.
    It returns the whole document, so nothing needs downloading from the original site.
    """

    name = "Open web index"
    URL = "https://api.infini-gram.io/"
    INDEX = "v4_dolma-v1_7_llama"
    raw = True  # needs the phrase exactly as written, capitals and punctuation included
    COMMON = 30  # a phrase in more documents than this is common wording

    def __init__(self, http: Http) -> None:
        self.http = http

    def phrases(self, ps: Sequence[str], n: int = 8) -> List[Paper]:
        out, seen, fails = [], set(), 0
        for p in ps:
            try:
                j = json.loads(self.http.get(self.URL, body=dict(index=self.INDEX, query_type="search_docs", query=p, maxnum=6, max_disp_len=40000), timeout=40))
            except (SourceError, ValueError):
                fails += 1
                if fails >= 2:
                    raise
                continue
            if j.get("error") or not 0 < j.get("cnt", 0) <= self.COMMON:
                continue
            for d in j.get("documents", []):
                if d.get("blocked") or d["doc_ix"] in seen:
                    continue
                seen.add(d["doc_ix"])
                out.append(self._paper(d))
        return out

    @staticmethod
    def _paper(d: dict) -> Paper:
        m = json.loads(d.get("metadata") or "{}")
        kind, m = (m.get("path") or "").split("/")[0], m.get("metadata") or {}
        x, text = m.get("metadata") or {}, "".join(s[0] for s in d["spans"])
        p = Paper("", id=f"index:{d['doc_ix']}", found_by=OpenIndex.name, year=str(x.get("year") or ""))
        if x.get("arxiv_id"):
            p.arxiv, p.id, text = x["arxiv_id"], "arxiv:" + x["arxiv_id"], plain_tex(text)
        elif kind.startswith("pes2o"):
            p.corpus = str(m.get("id") or "")
            p.url = f"https://api.semanticscholar.org/CorpusID:{p.corpus}"
        else:
            u = x.get("url") or str(m.get("id") or "")
            p.url, p.kind = (u if u.startswith("http") else ""), "web page"
        first = next((l.strip("# *") for l in text.split("\n") if 3 <= len(l.split()) <= 30), " ".join(text.split()[:14]))
        first = re.sub(r"\\[a-zA-Z]+\*?|[{}\\$]", " ", first)
        p.title = " ".join(first.split())[:160] or "Untitled document"
        if p.kind == "web page" and p.url and not (p.title[:1].isupper() and len(p.title.split()) <= 16 and not p.title.endswith((".", ","))):
            p.title = "Web page at " + (urlparse(p.url).hostname or "")
        p.text, p.access = " ".join(text.split()), "copy in an open index"
        return p


def plain_tex(t: str) -> str:
    t = re.sub(r"\\begin\{(equation|align|gather|eqnarray|figure|table)\*?\}.*?\\end\{\1\*?\}", " ", t, flags=re.S)
    t = re.sub(r"\\(?:cite[a-z]*|ref|eqref|label)\*?(?:\[[^\]]*\])*\{[^}]*\}", " ", t)
    t = re.sub(r"\$[^$]{0,300}\$", " ", t)
    return re.sub(r"[{}~]", " ", re.sub(r"\\[a-zA-Z]+\*?", " ", t))


def name_papers(ps: Sequence[Paper], http: Http) -> None:
    """Titles, authors and identifiers for papers known only by a Semantic Scholar or arXiv number."""
    todo = {(f"CorpusId:{p.corpus}" if p.corpus else f"ARXIV:{p.arxiv}"): p for p in ps if p.corpus or (p.arxiv and not p.authors)}
    if not todo:
        return
    try:
        got = json.loads(http.get("https://api.semanticscholar.org/graph/v1/paper/batch", dict(fields="title,authors,year,externalIds"), body={"ids": list(todo)}, tries=2,
                                  headers={"x-api-key": os.environ["S2_API_KEY"]} if os.environ.get("S2_API_KEY") else None))
    except (SourceError, ValueError):
        return
    for p, x in zip(todo.values(), got if isinstance(got, list) else []):
        if x:
            e = x.get("externalIds") or {}
            p.title, p.year = x.get("title") or p.title, str(x.get("year") or p.year)
            p.authors = ", ".join(a["name"] for a in (x.get("authors") or [])[:8] if a.get("name"))
            p.doi, p.arxiv, p.pmcid = p.doi or (e.get("DOI") or "").lower(), p.arxiv or e.get("ArXiv") or "", p.pmcid or (f"PMC{e['PubMedCentral']}" if e.get("PubMedCentral") else "")


class HAL:
    name = "HAL"
    URL = "https://api.archives-ouvertes.fr/search/"

    def __init__(self, http: Http) -> None:
        self.http = http

    def titles(self, ts: Sequence[str]) -> List[Paper]:
        return self._run(" OR ".join(map(_t, ts)), 3 * len(ts), "title_t")

    def _run(self, q: str, n: int, field: str = "fulltext_t") -> List[Paper]:
        j = json.loads(self.http.get(self.URL, dict(q=f"{field}:({q})", rows=n, wt="json", fl="title_s,authFullName_s,fileMain_s,uri_s,doiId_s,arxivId_s,producedDateY_i")))
        return [Paper((x.get("title_s") or [""])[0], authors=", ".join((x.get("authFullName_s") or [])[:8]), year=str(x.get("producedDateY_i") or ""), doi=x.get("doiId_s") or "",
                      arxiv=x.get("arxivId_s") or "", pdf=x.get("fileMain_s") or "", url=x.get("uri_s") or "", found_by=self.name) for x in j["response"]["docs"]]

    def phrases(self, ps: Sequence[str], n: int = 8) -> List[Paper]:
        return self._run(" OR ".join(map(_q, ps)), n)

    def keywords(self, ws: Sequence[str], n: int = 5) -> List[Paper]:
        return self._run(" AND ".join("(" + " OR ".join(g) + ")" for g in groups(ws)), n)


class CORE:
    """University and subject repositories worldwide.

    CORE searches titles, abstracts and whatever else it indexes; ``fullText`` is no longer a searchable field.
    The paper itself comes with the result or from CORE's own PDF link.
    """

    name = "CORE"
    URL = "https://api.core.ac.uk/v3/search/works/"

    def __init__(self, http: Http) -> None:
        self.http, self.key = http, os.environ.get("CORE_API_KEY", "")

    def titles(self, ts: Sequence[str]) -> List[Paper]:
        return self._run(" OR ".join(f"title:{_t(t)}" for t in ts), 3 * len(ts))

    def _run(self, q: str, n: int) -> List[Paper]:
        h = {"Authorization": f"Bearer {self.key}"} if self.key else None
        out = []
        for x in json.loads(self.http.get(self.URL, dict(q=q, limit=n), headers=h, timeout=45, tries=1)).get("results", []):
            arx = x.get("arxivId") or next((i.get("identifier", "") for i in x.get("identifiers") or [] if isinstance(i, dict) and i.get("type") == "arxiv_id"), "")
            num = re.search(r"core\.ac\.uk/download/(?:pdf/)?(\d+)", x.get("downloadUrl") or "")
            p = Paper(x.get("title") or "", doi=x.get("doi") or "", arxiv=arx, pdf="" if num else x.get("downloadUrl") or "", core=num.group(1) if num else "", year=str(x.get("yearPublished") or ""),
                      authors=", ".join(a.get("name", "") for a in (x.get("authors") or [])[:8]), url=f"https://core.ac.uk/works/{x.get('id')}", found_by=self.name,
                      snippet=x.get("abstract") or "")
            if len((x.get("fullText") or "").split()) > 200:
                p.text, p.access = " ".join(x["fullText"].split()), "full text"
            out.append(p)
        return out

    def phrases(self, ps: Sequence[str], n: int = 8) -> List[Paper]:
        return self._run(" OR ".join(map(_q, ps)), n)

    def keywords(self, ws: Sequence[str], n: int = 5) -> List[Paper]:
        return self._run(" AND ".join("(" + " OR ".join(g) + ")" for g in groups(ws)), n)


class ADS:
    """NASA ADS: full text of physics, astronomy and arXiv. Needs a free token."""

    name = "NASA ADS"
    URL = "https://api.adsabs.harvard.edu/v1/search/query"

    def __init__(self, http: Http) -> None:
        self.http, self.key = http, os.environ.get("ADS_API_TOKEN", "")
        self.off = not self.key

    def phrases(self, ps: Sequence[str], n: int = 8) -> List[Paper]:
        if not self.key:
            return []
        j = json.loads(self.http.get(self.URL, dict(q=" OR ".join(f"full:{_q(p)}" for p in ps), fl="title,author,year,doi,identifier", rows=n), headers={"Authorization": f"Bearer {self.key}"}))
        out = []
        for x in j["response"]["docs"]:
            a = next((i.split(":", 1)[1] for i in x.get("identifier", []) if i.lower().startswith("arxiv:")), "")
            out.append(Paper((x.get("title") or [""])[0], authors=", ".join(x.get("author", [])[:8]), year=x.get("year", ""), doi=(x.get("doi") or [""])[0], arxiv=a, found_by=self.name))
        return out


class Mcp:
    """Minimal client for a public search server that speaks MCP over HTTP."""

    def __init__(self, url: str, http: Http, gap: float, auth: Optional[dict] = None) -> None:
        self.url, self.http, self.gap, self.auth = url, http, gap, auth or {}
        self.host = urlparse(url).hostname or ""
        self.lock, self.session, self.ready = threading.Lock(), {}, False

    def _post(self, method: str, params: dict) -> dict:
        r = self.http.s.post(self.url, json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, timeout=45,
                             headers={"Accept": "application/json, text/event-stream", "Content-Type": "application/json", **self.auth, **self.session})
        if r.status_code == 429:
            raise SourceError("rate limited")
        if r.status_code != 200:
            raise SourceError(f"HTTP {r.status_code}")
        if r.headers.get("mcp-session-id"):
            self.session = {"mcp-session-id": r.headers["mcp-session-id"]}
        t = r.content.decode("utf-8", "replace")
        data = [l[5:] for l in t.splitlines() if l.startswith("data:")]
        return json.loads(data[-1] if data else t)

    def call(self, tool: str, args: dict) -> str:
        """Text answer of one tool call. After a refusal the server is left alone for ten minutes."""
        key = hashlib.sha1((self.url + tool + json.dumps({k: v for k, v in args.items() if k != "session_id"}, sort_keys=True)).encode()).hexdigest()
        cache = self.http.cache / key if self.http.cache else None
        if cache and cache.exists():
            return cache.read_text(encoding="utf-8")
        with self.lock:
            if self.http.is_down(self.host):
                raise SourceError(f"{self.host}: {self.http.paused[self.host][1]}")
            pace(self.host, self.gap)
            try:
                if not self.ready:
                    self._post("initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "PassageTrace", "version": "0.2"}})
                    self.ready = True
                j = self._post("tools/call", {"name": tool, "arguments": args})
            except (requests.RequestException, ValueError, SourceError) as e:
                why = str(e) if isinstance(e, SourceError) else type(e).__name__
                self.http.fail[self.host] = self.http.fail.get(self.host, 0) + 1
                self.http.trouble[self.host] = why
                if why == "rate limited" or self.http.fail[self.host] >= 3:
                    self.http.paused[self.host] = (time.time() + 600, why)
                raise SourceError(f"{self.host}: {why}")
        if "error" in j or (j.get("result") or {}).get("isError"):
            text = str(j.get("error") or j["result"].get("content"))[:200]
            if "rate" in text.lower() and "limit" in text.lower():
                self.http.paused[self.host], self.http.trouble[self.host] = (time.time() + 600, "rate limited"), "rate limited"
            raise SourceError(f"{self.host}: {text}")
        out = "\n".join(c.get("text", "") for c in j["result"].get("content", []))
        if cache:
            cache.write_text(out, encoding="utf-8")
        return out


def clean_title(t: str) -> str:
    """A page title without the site's additions, so the same paper is recognised on different sites."""
    t = re.sub(r"^\[\d{4}\.\d{4,5}\]\s*|^\s*[\[(]pdf[\])]\s*", "", t.strip(), flags=re.I)
    t = re.sub(r"\s*:\s*[^:]{4,80}:\s*Vol\.? \d+,.*$", "", t)  # "Title: Journal: Vol 27, No 9"
    t = re.sub(r"\s+\|\s+(?:Academia|PLOS|ACM|IEEE|Neuroradiology|Request PDF)\b.*$", "", t, flags=re.I)
    t = re.sub(r"\s*[|\-–]\s*(?:arXiv|PMC|PubMed|ScienceDirect|Paperity|Scholar Inbox|ResearchGate|SpringerLink|Springer Nature Link|IEEE Xplore|Semantic Scholar|Academia\.edu|OpenReview|University of [\w ]+Explorer)\b.*$", "", t, flags=re.I)
    return re.sub(r"\s*[\[(]pdf[\])]\s*$", "", t, flags=re.I).strip() or t


def from_url(url: str, title: str, text: str, by: str) -> Paper:
    """A search hit as a Paper, recognising arXiv, PubMed Central and DOI addresses."""
    p = Paper(title or url, url=url, snippet=" ".join((text or "").split()), kind="web page", found_by=by)
    a = re.search(r"arxiv\.org/(?:abs|pdf|html)/([\w.\-]+(?:/\d+)?)", url) or re.search(r"alphaxiv\.org/(?:\w+/)?(\d{4}\.\d{4,5})", url)
    c, d = re.search(r"/(PMC\d+)", url), re.search(r"doi\.org/(10\.\d{4,9}/[^?#]+)", url)
    if a:
        p.arxiv, p.kind = re.sub(r"(v\d+)?(\.pdf)?$", "", a.group(1)), "paper"
    elif c:
        p.pmcid, p.kind = c.group(1), "paper"
    elif d:
        p.doi, p.kind = d.group(1).lower(), "paper"
    else:  # a publisher's page still names the paper, and stays a page that may be opened
        m = re.search(r"/doi/(?:abs/|full/|pdf/|epdf/)?(10\.\d{4,9}/[^?#]+)", url)
        p.doi = m.group(1).lower() if m else ""
    p.id = f"arxiv:{p.arxiv}" if p.arxiv else p.pmcid or (p.doi if p.kind == "paper" else "") or url
    p.title = clean_title(p.title)[:200]
    w = p.title.split()
    if len(w) > 4 and sum(len(x) == 1 for x in w) > 0.35 * len(w) or p.title.lower() in ("elsarticle template", "untitled", "n/a", "microsoft word"):
        p.title = f"Untitled document at {urlparse(url).hostname}"  # the file's own title is useless
    return p


class Exa:
    """Finds pages by meaning, so it can reach the source of a reworded sentence."""

    name = "Exa"
    URL = "https://mcp.exa.ai/mcp"

    def __init__(self, http: Http) -> None:
        k = os.environ.get("EXA_API_KEY", "")
        self.mcp = Mcp(self.URL, http, 0.6, {"x-api-key": k} if k else None)

    def sentences(self, qs: Sequence[str], n: int = 6) -> List[Paper]:
        out = []
        for q in qs:
            t = self.mcp.call("web_search_exa", {"query": q, "numResults": n})
            for part in re.split(r"(?m)^(?=Title: )", t):
                u = re.search(r"(?m)^URL: (\S+)", part)
                if u:
                    title = re.search(r"(?m)^Title: (.*)$", part)
                    body = re.split(r"(?m)^(?:Text|Highlights|Summary):", part, maxsplit=1)
                    out.append(from_url(u.group(1), title.group(1).strip() if title else "", body[-1], self.name))
        return out


class Parallel:
    """Live web search, and copies of public pages it already holds, which saves downloading them again."""

    name = "Parallel"
    URL = "https://search.parallel.ai/mcp"

    def __init__(self, http: Http) -> None:
        import uuid

        k = os.environ.get("PARALLEL_API_KEY", "")
        self.mcp, self.sid = Mcp(self.URL, http, 0.6, {"Authorization": f"Bearer {k}"} if k else None), str(uuid.uuid4())

    def sentences(self, qs: Sequence[str], n: int = 10) -> List[Paper]:
        out = []
        for q in qs:
            w = q.split()
            j = json.loads(self.mcp.call("web_search", {"objective": "Find the paper that contains this sentence: " + q, "search_queries": [" ".join(w[:9]), " ".join(w[9:18]) or q], "session_id": self.sid}))
            out += [from_url(x.get("url", ""), x.get("title") or "", " ".join(x.get("excerpts") or []), self.name) for x in j.get("results", [])[:n]]
        return out

    def copy(self, url: str) -> str:
        """Text of a page from Parallel's store. Never triggers a fresh visit to the site."""
        j = json.loads(self.mcp.call("web_fetch", {"urls": [url], "full_content": True, "allow_live_fetch": False, "session_id": self.sid}))
        r = (j.get("results") or [{}])[0]
        return plain_markdown(r.get("full_content") or " ".join(r.get("excerpts") or []))


def plain_markdown(t: str) -> str:
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
    return pdf_clean(re.sub(r"(?m)^\s*#+\s*|[*_`|]{1,3}", " ", plain_tex(t)))


class Crossref:
    name = "Crossref"

    def __init__(self, http: Http) -> None:
        self.http = http

    def resolve(self, ref: str) -> Optional[Paper]:
        j = json.loads(self.http.get("https://api.crossref.org/works", {"query.bibliographic": ref[:400], "rows": 1, "select": "DOI,title,author,issued"}))
        for x in j["message"]["items"]:
            t = (x.get("title") or [""])[0]
            if len(t) > 15 and fuzz.partial_ratio(t.lower(), ref.lower()) >= 88:
                return Paper(t, doi=x.get("DOI", ""), found_by="reference list",
                             authors=", ".join(f"{a.get('family', '')} {a.get('given', '')[:1]}" for a in (x.get("author") or [])[:8]))
        return None


def _xml():
    return etree.XMLParser(resolve_entities=False, no_network=True, recover=True, huge_tree=True)


# -------------------------------------------------------------- full text
def jats_text(data: bytes) -> str:
    root = etree.fromstring(data, _xml())
    if root is None:
        return ""
    for tag in ("ref-list", "table-wrap", "disp-formula", "tex-math", "xref"):
        for el in list(root.iter(tag)):
            if tag == "xref" and el.get("ref-type") not in ("bibr",):
                continue
            tail, par = el.tail or "", el.getparent()
            if par is None:
                continue
            prev = el.getprevious()
            if prev is not None:
                prev.tail = (prev.tail or "") + " " + tail
            else:
                par.text = (par.text or "") + " " + tail
            par.remove(el)
    out = []
    for part in list(root.iter("abstract")) + list(root.iter("body")):
        for p in part.iter("p"):
            if any(a.tag == "p" for a in p.iterancestors()):
                continue
            t = " ".join("".join(p.itertext()).split())
            if t:
                out.append(re.sub(r"\s+([.,;:)])", r"\1", re.sub(r"[\[(][\s,;–\-]*[\])]", "", t)))
    return " ".join(" ".join(out).split())


def open_paper(p: Paper, http: Http, crawler: Optional[Crawler] = None, store: Optional[Parallel] = None) -> Paper:
    """Fill ``p.text`` from the first open copy that works. Never touches paywalled pages."""
    if p.text:
        p.tokens = tokenize(p.text)
        return p
    ways: List[Callable[[], str]] = []
    if p.pmcid:
        n = p.pmcid.replace("PMC", "")
        ways.append(lambda: jats_text(http.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", dict(db="pmc", id=n, retmode="xml"))))
        ways.append(lambda: jats_text(http.get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{p.pmcid}/fullTextXML", tries=1)))
    if store is not None:
        for u in dict.fromkeys(x for x in (f"https://arxiv.org/pdf/{p.arxiv}" if p.arxiv else "", p.url if p.kind == "web page" else "", p.pdf) if x and not link_only(x)):
            ways.append(lambda u=u: store.copy(u))
    if p.arxiv:
        ways.append(lambda: _pdf(http.arxiv(p.arxiv)))
    if p.core and os.environ.get("CORE_API_KEY"):  # CORE's own download service; its public PDF links refuse programs
        ways.append(lambda: _pdf(http.get(f"https://api.core.ac.uk/v3/outputs/{p.core}/download", headers={"Authorization": f"Bearer {os.environ['CORE_API_KEY']}"}, timeout=30, tries=1)))
    if crawler is not None:  # any other site: only as its robots.txt allows
        for u in dict.fromkeys(x for x in (p.pdf, p.url if p.kind == "web page" else "") if x and "arxiv.org" not in x):
            ways.append(lambda u=u: crawler.fetch(u))
    for w in ways:
        try:
            t = w()
        except Refused as e:
            p.note = str(e)
            continue
        except Exception:
            continue
        if len(t.split()) > 200:
            p.text, p.access = " ".join(t.split()), "full text"
            break
    if not p.text and p.snippet:
        p.text, p.access = " ".join(p.snippet.split()), "snippet only"
    if not p.text:
        p.access = "not available"
    p.tokens = tokenize(p.text)
    return p


def _pdf(data: bytes) -> str:
    return pdf_text(data) if data[:5] == b"%PDF-" else ""
