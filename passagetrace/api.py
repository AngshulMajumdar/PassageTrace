"""One call from a manuscript to a labelled report. The command line and the web API both use it."""
from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

from .agent import Config, Result, Step, run
from .crawl import Crawler, Refused
from .judge import judge_all
from .report import Summary, matches, page, summarise, to_json
from .text import read

TIME = {"quick": 600, "standard": 1200, "deep": 2700}  # limits in seconds
MOST = 160  # matches sent to the judge, longest first


@dataclass
class Report:
    result: Result
    summary: Summary

    @property
    def data(self) -> dict:
        """Everything in the report, as plain JSON types."""
        return to_json(self.result, self.summary)

    @property
    def html(self) -> str:
        return page(self.result, self.summary)


def label(report: Report, judge) -> None:
    """Add the judge's labels. A judge that fails leaves the report as it was, with the reason noted."""
    r, s = report.result, report.summary
    if judge is None:
        s.judge_note = "No judge was set up."
        return
    found = matches(r, s)
    keys = sorted(found, key=lambda k: -max(found[k].words, 60 * (k[0] == "rw")))[:MOST]
    try:
        judge_all([found[k] for k in keys], judge.score)
    except Exception as e:
        s.judge_note = f"{type(e).__name__}: {str(e)[:300]}"
        return
    s.judged, s.judge, s.judge_note = {k: found[k] for k in keys}, judge.name, ""


def check_manuscript(source: str, depth: str = "standard", judge=None, exclude: Sequence[str] = (), files: Sequence[str] = (), web: bool = True,
                     paraphrase: bool = True, openalex_key: str = "", on_step: Optional[Callable[[Step], None]] = None) -> Report:
    """``source`` is a file (PDF, DOCX, TEX, TXT, MD), an https link to a PDF, or an arXiv number.

    ``judge`` comes from ``load_judge``. ``files`` are further papers of yours to compare with.
    """
    if depth not in TIME:
        raise ValueError(f"depth must be one of {', '.join(TIME)}")
    temp, exclude = "", list(exclude)
    try:
        if not os.path.exists(source):
            temp, known = download(source)
            source, exclude = temp, exclude + ([known] if known else [])
        cfg = Config(depth=depth, seconds=TIME[depth], exclude=exclude, files=list(files), web=web, paraphrase=paraphrase, openalex_key=openalex_key)
        r = run(read(source), cfg, on_step)
    finally:
        if temp:
            os.remove(temp)
    report = Report(r, summarise(r))
    label(report, judge)
    return report


def download(link: str) -> Tuple[str, str]:
    """Fetch a manuscript. Returns a temporary file and, for arXiv, its number, so it is not compared with itself."""
    link = link.strip()
    a = re.fullmatch(r"(?:arxiv:)?\s*(\d{4}\.\d{4,5})(?:v\d+)?", link, re.I) or re.search(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", link)
    url = f"https://arxiv.org/pdf/{a.group(1)}" if a else link
    if not url.startswith("https://"):
        raise ValueError(f"{link!r} is not a file here, an arXiv number or an https link")
    c = Crawler()
    try:
        if not c.allowed(url):
            raise Refused("that site does not allow programs to download files")
        r = c._get(url)
        if r.status_code != 200 or r.content[:5] != b"%PDF-":
            raise Refused("the link did not lead to a PDF")
    except Refused as e:
        raise ValueError(f"could not get the manuscript: {e}")
    except Exception as e:
        raise ValueError(f"could not get the manuscript: {type(e).__name__}")
    fd, path = tempfile.mkstemp(suffix=".pdf")
    with os.fdopen(fd, "wb") as f:
        f.write(r.content)
    return path, a.group(1) if a else ""
