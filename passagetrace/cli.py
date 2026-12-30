"""passagetrace check paper.pdf · passagetrace serve · passagetrace test-judge"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .judge import MODEL, load_judge, self_test

LOOPBACK = ("127.0.0.1", "localhost", "::1")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="passagetrace", description="Finds, live, the papers a manuscript shares text with.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def judged(q, default=""):
        q.add_argument("--judge", default=default, help='"local", "none", or the address of a model server such as http://localhost:8080/v1 (default: $JUDGE, else none)')
        q.add_argument("--model", default="", help=f"model name (default: $JUDGE_MODEL, else {MODEL})")

    c = sub.add_parser("check", help="check one manuscript")
    c.add_argument("manuscript", help="a file, an arXiv number or an https link to a PDF")
    c.add_argument("-o", "--output", default="similarity_report.html", help="where to write the report; the data goes next to it as .json")
    c.add_argument("--depth", choices=("quick", "standard", "deep"), default="standard")
    c.add_argument("--exclude", action="append", default=[], metavar="DOI|ARXIV|TITLE", help="a paper to leave out; may be repeated")
    c.add_argument("--compare-with", nargs="+", default=[], metavar="FILE", help="papers of your own to compare with")
    c.add_argument("--no-web", action="store_true", help="send nothing to the two web search services")
    judged(c)
    s = sub.add_parser("serve", help="run the web API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--parallel", type=int, default=4, help="checks running at once")
    judged(s)
    t = sub.add_parser("test-judge", help="score the judge on labelled examples")
    t.add_argument("examples", nargs="?", help="your own examples as JSON")
    judged(t, "local")
    a = p.parse_args(argv)

    token = os.environ.get("PASSAGETRACE_TOKEN", "")
    if a.cmd == "serve" and a.host not in LOOPBACK and not token:
        p.error("set PASSAGETRACE_TOKEN before serving beyond this computer, or anyone who can reach it could use it")
    try:
        judge = load_judge(a.judge, a.model)
    except (ValueError, ImportError) as e:
        p.error(f"{e}" + ('. For the local judge: pip install "passagetrace[llm]"' if isinstance(e, ImportError) else ""))

    if a.cmd == "serve":
        import uvicorn

        from .server import create_app

        uvicorn.run(create_app(judge, token, a.parallel), host=a.host, port=a.port)
        return 0
    if a.cmd == "test-judge":
        if judge is None:
            p.error("there is no judge to test")
        r = self_test(judge.score, a.examples)
        print(f"{r['right']} of {r['n']} right, using {judge.name}")
        for k, (x, n) in r["groups"].items():
            print(f"  {k}: {x} of {n}")
        for w in r["wrong"]:
            print(f"  wrong: should be {w['should_be']} (score {w['p']}): {w['text'][:120]}")
        return 0

    from .api import check_manuscript

    try:
        r = check_manuscript(a.manuscript, a.depth, judge, a.exclude, a.compare_with, web=not a.no_web, on_step=lambda s: print("  " + s.note, file=sys.stderr, flush=True))
    except ValueError as e:
        print(f"passagetrace: {e}", file=sys.stderr)
        return 1
    d = r.data
    with open(a.output, "w", encoding="utf-8") as f:
        f.write(r.html)
    with open(os.path.splitext(a.output)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    print(f"{d['overlap_percent']}% of words match a paper that was found")
    if r.summary.judge:
        print(f"{d['needs_attention_percent']}% may be copied from others, in the judge's view")
        if d["own_uncited_percent"] is not None:
            print(f"{d['own_uncited_percent']}% is the authors' own earlier work, not cited")
    else:
        print(f"no labels: {r.summary.judge_note}")
    print(f"report: {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
