"""The web API. A check takes minutes, so it is a job: start it, ask how it is going, collect the report."""
from __future__ import annotations

import hmac
import os
import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from . import __version__
from .api import check_manuscript
from .judge import LABELS, Match, judge_all

TYPES = (".pdf", ".docx", ".tex", ".txt", ".md")
MAX_BYTES, KEEP, WAITING = 50_000_000, 100, 50


class Pair(BaseModel):
    kind: Literal["exact", "reworded"] = "exact"
    manuscript: str = Field(min_length=1, max_length=20_000)
    source: str = Field("", max_length=20_000, description="Needed for reworded pairs")
    same_author: bool = False
    in_reference_list: bool = False
    cited_nearby: bool = False


class Pairs(BaseModel):
    pairs: List[Pair] = Field(min_length=1, max_length=160)


class _OneAtATime:
    """A local model answers one check at a time."""

    def __init__(self, judge) -> None:
        self.judge, self.name, self.lock = judge, judge.name, threading.Lock()

    def score(self, items):
        with self.lock:
            return self.judge.score(items)


def create_app(judge=None, token: str = "", parallel: int = 4) -> FastAPI:
    """``token``: when set, every request must send it as ``Authorization: Bearer <token>``."""
    judge = _OneAtATime(judge) if judge is not None else None
    jobs: Dict[str, dict] = {}
    lock, pool = threading.Lock(), ThreadPoolExecutor(parallel)

    def allowed(authorization: str = Header("")) -> None:
        if token and not hmac.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "missing or wrong token")

    app = FastAPI(title="PassageTrace", version=__version__, description="Finds, live, the papers a manuscript shares text with, and labels each match with a language model.",
                  dependencies=[Depends(allowed)])

    def get(job: str) -> dict:
        if job not in jobs:
            raise HTTPException(404, "no such check; finished checks are kept in memory only")
        return jobs[job]

    def work(j: dict, folder: str, kw: dict) -> None:
        def step(s) -> None:
            j["actions"], j["papers_compared"], j["latest"] = j["actions"] + 1, j["papers_compared"] + len(s.opened), s.note

        j["status"], j["started"] = "running", time.time()
        try:
            j["report"] = check_manuscript(judge=judge, on_step=step, **kw)
            j["status"] = "done"
        except Exception as e:
            j["status"], j["error"] = "failed", str(e)[:500] or type(e).__name__
        finally:
            j["seconds"] = round(time.time() - j["started"])
            shutil.rmtree(folder, ignore_errors=True)

    def view(j: dict) -> dict:
        out = {k: j[k] for k in ("id", "status", "actions", "papers_compared", "latest", "seconds", "error") if j.get(k) is not None}
        if j["status"] == "done":
            out["result"] = j["report"].data
        return out

    def save(folder: str, up: UploadFile) -> str:
        ext = os.path.splitext(up.filename or "")[1].lower()
        if ext not in TYPES:
            raise HTTPException(415, f"files must be one of {', '.join(TYPES)}")
        data = up.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "file too large")
        path = os.path.join(folder, uuid.uuid4().hex + ext)
        with open(path, "wb") as f:
            f.write(data)
        return path

    @app.get("/v1/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "judge": judge.name if judge else None}

    @app.post("/v1/checks", status_code=202)
    def start(manuscript: Optional[UploadFile] = File(None, description="PDF, DOCX, TEX, TXT or MD"), link: str = Form("", description="Or an arXiv number, or an https link to a PDF"),
              depth: Literal["quick", "standard", "deep"] = Form("standard"), exclude: str = Form("", description="DOIs, arXiv numbers or titles to leave out, one per line"),
              web: bool = Form(True), paraphrase: bool = Form(True), compare_with: List[UploadFile] = File([], description="Papers of your own to compare with"),
              x_openalex_key: str = Header("", description="Your own OpenAlex key, used for this check only")) -> dict:
        """Start a check. Returns its id at once."""
        if bool(manuscript) == bool(link.strip()):
            raise HTTPException(422, "send either a manuscript file or a link")
        if not manuscript and not link.strip().lower().startswith("https://") and not link.strip().lower().replace("arxiv:", "").strip()[:4].isdigit():
            raise HTTPException(422, "the link must be an arXiv number or start with https://")
        if len(compare_with) > 20:
            raise HTTPException(422, "at most 20 papers to compare with")
        folder = tempfile.mkdtemp(prefix="passagetrace_")
        try:
            kw = dict(source=save(folder, manuscript) if manuscript else link.strip(), depth=depth, web=web, paraphrase=paraphrase, openalex_key=x_openalex_key.strip(),
                      exclude=[x.strip() for x in exclude.splitlines() if x.strip()], files=[save(folder, u) for u in compare_with])
        except HTTPException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        j = {"id": uuid.uuid4().hex, "status": "waiting", "actions": 0, "papers_compared": 0, "latest": None, "seconds": None, "error": None}
        with lock:
            if sum(x["status"] == "waiting" for x in jobs.values()) >= WAITING:
                shutil.rmtree(folder, ignore_errors=True)
                raise HTTPException(429, "too many checks are waiting; try again later")
            for old in [k for k, x in jobs.items() if x["status"] in ("done", "failed")][: max(0, len(jobs) - KEEP + 1)]:
                del jobs[old]
            jobs[j["id"]] = j
        pool.submit(work, j, folder, kw)
        return view(j)

    @app.get("/v1/checks/{job}")
    def progress(job: str) -> dict:
        """How a check is going and, once it is done, its result."""
        return view(get(job))

    @app.get("/v1/checks/{job}/report", response_class=HTMLResponse)
    def report(job: str) -> str:
        """The report as a web page."""
        j = get(job)
        if j["status"] != "done":
            raise HTTPException(409, f"this check is {j['status']}")
        return j["report"].html

    @app.delete("/v1/checks/{job}", status_code=204)
    def forget(job: str) -> None:
        """Remove a finished check from memory."""
        if get(job)["status"] in ("waiting", "running"):
            raise HTTPException(409, "this check has not finished")
        del jobs[job]

    @app.post("/v1/judge")
    def ask(body: Pairs) -> List[dict]:
        """The language model alone: label pairs of text you already have."""
        if judge is None:
            raise HTTPException(503, "this server was started without a judge")
        ms = [Match(p.kind, p.manuscript, p.source, p.same_author, p.in_reference_list, p.cited_nearby) for p in body.pairs]
        try:
            judge_all(ms, judge.score)
        except Exception as e:
            raise HTTPException(502, f"the judge failed: {str(e)[:300]}")
        return [{"label": LABELS[m.label][0], "needs_attention": m.attention, "score": round(m.p, 3), "why": m.why} for m in ms]

    return app
