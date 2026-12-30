"""The web API, the command line and the judge backends, without network or model."""
import http.server
import json
import math
import threading
import time

import pytest
from fastapi.testclient import TestClient

from passagetrace import api, cli, server
from passagetrace.judge import RemoteJudge, combine, load_judge
from passagetrace.sources import Http, Paper, SourceError

SRC = "The residual therefore stays orthogonal to every atom chosen so far, and no atom is ever selected twice during the greedy pursuit of the signal."
FILL = " ".join(f"Our drone photographed panel number {w} under diffuse morning light before the crew cleaned it." for w in "one two three four five six seven eight nine".split())
DOC = f"Inspecting blades at sea\nAbstract\n{FILL} {SRC} {FILL}\nReferences\n[1] B. Someone, Some paper on blades, 2001.\n"


class Always:
    name = "test/judge"

    def score(self, items):
        return [0.9] * len(items)


@pytest.fixture
def offline(monkeypatch):
    def refuse(*a, **k):
        raise SourceError("offline")

    monkeypatch.setattr(Http, "get", refuse)
    lib = type("L", (), {"name": "L", "URL": "https://l.test/x", "phrases": lambda s, ps, n=8: [Paper("Another paper altogether", doi="10.1/a", snippet=SRC)]})()
    real = api.run
    monkeypatch.setattr(api, "run", lambda ms, cfg, on_step=None: real(ms, cfg, on_step, engines=[lib]))


def client(judge=Always(), **k):
    return TestClient(server.create_app(judge, **k))


def wait(c, i, **k):
    for _ in range(300):
        j = c.get(f"/v1/checks/{i}", **k).json()
        if j["status"] in ("done", "failed"):
            return j
        time.sleep(0.05)
    raise AssertionError("the check never finished")


def test_a_check_from_start_to_report(offline):
    c = client()
    r = c.post("/v1/checks", files={"manuscript": ("m.txt", DOC)}, data={"paraphrase": "false", "web": "false"})
    assert r.status_code == 202
    i = r.json()["id"]
    j = wait(c, i)
    assert j["status"] == "done" and j["actions"] > 0
    m = j["result"]["sources"][0]["matches"][0]
    assert m["label"] == "Copied without credit" and m["needs_attention"] is True and "orthogonal" in m["source"]
    assert "Copied without credit" in c.get(f"/v1/checks/{i}/report").text
    assert c.delete(f"/v1/checks/{i}").status_code == 204 and c.get(f"/v1/checks/{i}").status_code == 404


def test_a_failing_judge_keeps_the_report(offline):
    class Broken:
        name = "broken"

        def score(self, items):
            raise RuntimeError("out of memory")

    c = client(Broken())
    j = wait(c, c.post("/v1/checks", files={"manuscript": ("m.txt", DOC)}, data={"paraphrase": "false"}).json()["id"])
    assert j["status"] == "done" and j["result"]["overlap_percent"] > 0 and "out of memory" in j["result"]["judge"]


def test_bad_requests():
    c = client()
    assert c.post("/v1/checks").status_code == 422
    assert c.post("/v1/checks", files={"manuscript": ("m.exe", "x")}).status_code == 415
    for bad in ("file:///etc/passwd", "http://example.com/a.pdf", "/etc/passwd", "../secret.txt"):
        assert c.post("/v1/checks", data={"link": bad}).status_code == 422
    assert c.get("/v1/checks/nope").status_code == 404 and c.get("/v1/checks/nope/report").status_code == 404
    j = wait(c, c.post("/v1/checks", files={"manuscript": ("m.txt", "")}).json()["id"])
    assert j["status"] == "failed" and j["error"]


def test_links_never_read_local_files_or_private_addresses(tmp_path):
    c = client()
    for bad in ("https://127.0.0.1/a.pdf", "https://169.254.169.254/latest", "https://localhost/a.pdf"):
        j = wait(c, c.post("/v1/checks", data={"link": bad}).json()["id"])
        assert j["status"] == "failed" and "could not get" in j["error"]
    (tmp_path / "2301.00001").write_text(DOC)
    import os
    old = os.getcwd()
    os.chdir(tmp_path)
    try:  # a file that happens to be named like the link must not be opened
        with pytest.raises(ValueError):
            api.check_manuscript("https://127.0.0.1/a.pdf")
    finally:
        os.chdir(old)


def test_token():
    c = client(token="s3cret")
    assert c.get("/v1/health").status_code == 401 and c.get("/v1/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.get("/v1/health", headers={"Authorization": "Bearer s3cret"}).json()["judge"] == "test/judge"
    with pytest.raises(SystemExit):
        cli.main(["serve", "--host", "0.0.0.0"])


def test_the_judge_alone():
    c = client()
    r = c.post("/v1/judge", json={"pairs": [{"manuscript": SRC, "source": SRC}, {"manuscript": SRC, "source": SRC, "same_author": True}, {"kind": "reworded", "manuscript": "a", "source": "b", "in_reference_list": True, "cited_nearby": True}]}).json()
    assert [x["label"] for x in r] == ["Copied without credit", "Same author's earlier wording", "Reworded, source cited"]
    assert client(None).post("/v1/judge", json={"pairs": [{"manuscript": "a"}]}).status_code == 503


class Model(http.server.BaseHTTPRequestHandler):
    """Answers SPECIFIC, whatever letter stands for it, unless told to misbehave."""
    mode, seen = "ok", []

    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Model.seen.append((b, self.headers.get("Authorization")))
        q = b["messages"][0]["content"]
        yes = "B" if "B = SPECIFIC" in q or "B = SAME STATEMENTS" in q else "A"
        top = [{"token": yes, "logprob": math.log(0.9)}, {"token": " " + ("A" if yes == "B" else "B"), "logprob": math.log(0.1)}]
        if Model.mode == "thinking":
            top = [{"token": "<think>", "logprob": 0.0}]
        c = {"logprobs": None if Model.mode == "none" else {"content": [{"top_logprobs": top}]}}
        out = json.dumps({"choices": [c]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def test_remote_judge():
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    try:
        j = load_judge(f"http://127.0.0.1:{s.server_port}/v1", "some-model", "k")
        assert isinstance(j, RemoteJudge)
        assert j.score([("exact", SRC, SRC), ("reworded", "a", "b")]) == pytest.approx([0.9, 0.9])
        assert Model.seen[0][0]["model"] == "some-model" and Model.seen[0][1] == "Bearer k" and len(Model.seen) == 4
        for mode, say in (("none", "log-probabilities"), ("thinking", "thinking")):
            Model.mode = mode
            with pytest.raises(RuntimeError, match=say):
                j.score([("exact", "a", "b")])
    finally:
        Model.mode = "ok"
        s.shutdown()


def test_judge_choices(monkeypatch):
    monkeypatch.delenv("JUDGE", raising=False)
    assert load_judge() is None and load_judge("none") is None
    with pytest.raises(ValueError):
        load_judge("somewhere")
    assert combine([2.0, -2.0]) == pytest.approx([1 / (1 + math.exp(-2))]) and combine([3.0, 3.0]) == [0.5]


def test_command_line(offline, tmp_path, monkeypatch, capsys):
    f, out = tmp_path / "m.txt", tmp_path / "r.html"
    f.write_text(DOC)
    monkeypatch.setattr(cli, "load_judge", lambda *a: Always())
    assert cli.main(["check", str(f), "-o", str(out), "--no-web"]) == 0
    assert "Copied without credit" in out.read_text() and json.loads((tmp_path / "r.json").read_text())["overlap_percent"] > 0
    assert "may be copied from others" in capsys.readouterr().out
    assert cli.main(["check", str(tmp_path / "missing.pdf")]) == 1
