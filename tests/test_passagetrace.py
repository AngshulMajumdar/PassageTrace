"""Offline tests: `pytest`. No network; search engines are replaced by a small in-memory library."""
import json

import pytest

from passagetrace import Config, run
from passagetrace.agent import Session
from passagetrace.align import Index
from passagetrace.report import page, summarise, to_json
from passagetrace.sources import Http, OpenAlex, Paper, SemanticScholar, Arxiv, SourceError, jats_text
from passagetrace.text import from_text, keywords, phrases, read, tokenize

SRC = ("Orthogonal matching pursuit selects the dictionary atom most correlated with the current residual and then "
       "recomputes the coefficients by least squares over the whole active set. The residual therefore stays orthogonal "
       "to every atom chosen so far, and no atom is ever selected twice during the pursuit.")
FILL = " ".join(f"Our turbine blade inspection drone photographed panel number {w} under diffuse morning light before the crew cleaned it." for w in
                "one two three four five six seven eight nine ten eleven twelve".split())
DOC = f"Drones for inspecting turbine blades at sea\nA. Writer\nAbstract\n{FILL} {SRC} {FILL}\nReferences\n[1] B. Someone, Matching pursuit revisited for sparse coding, 2001.\n[2] C. Other, A different paper about turbines, 2002.\n[3] D. Third, Yet another paper about blades, 2003.\n"


class Library:
    name, URL = "Library", "https://library.test/x"

    def __init__(self, papers):
        self.p = papers

    def _copy(self, p):
        return Paper(p.title, doi=p.doi, authors=p.authors, snippet=p.snippet)

    def phrases(self, ps, n=8):
        return [self._copy(p) for p in self.p if any(q.lower() in " ".join(t.w for t in tokenize(p.snippet)) for q in ps)][:n]

    def keywords(self, ws, n=5):
        return [self._copy(p) for p in self.p if sum(w in p.snippet.lower() for w in ws) >= 3][:n]


@pytest.fixture
def offline(monkeypatch):
    def refuse(*a, **k):
        raise SourceError("offline")
    monkeypatch.setattr(Http, "get", refuse)


def go(doc, papers, **cfg):
    return run(from_text(doc), Config(paraphrase=False, **cfg), engines=[Library(papers)])


def test_verbatim_source_found_and_scored(offline):
    r = go(DOC, [Paper("Matching pursuit revisited for sparse coding", doi="10.1/a", authors="B Someone", snippet="Intro words here. " + SRC),
                 Paper("Gardening", doi="10.1/b", snippet="Tulips grow in spring gardens with regular water and light.")])
    s = summarise(r)
    assert [i.paper.doi for i in s.items] == ["10.1/a"]
    assert s.items[0].cited and not s.items[0].same_author
    n = len(tokenize(SRC))
    assert s.matched == n and abs(s.overall - 100 * n / s.words) < 1e-9
    j = to_json(r, s)
    json.dumps(j)
    assert "orthogonal" in j["sources"][0]["matches"][0]["source"].lower()
    assert "<mark" in page(r, s)


def test_clean_manuscript_scores_zero(offline):
    r = go(DOC, [Paper("Gardening", doi="10.1/b", snippet="Tulips grow in spring gardens with regular water and light.")])
    assert summarise(r).overall == 0 and r.status in ("STALLED", "SUCCESS", "BLOCKED", "BUDGET_EXHAUSTED")


def test_own_preprint_is_left_out(offline):
    p = [Paper("Drones for inspecting turbine blades at sea", doi="10.1/own", snippet=SRC)]
    r = go(DOC, p)
    assert not r.hits and r.own
    p = [Paper("Another title entirely for this work", doi="10.1/own2", snippet=SRC)]
    assert not go(DOC, p, exclude=["https://doi.org/10.1/OWN2"]).hits


def test_words_shared_by_two_sources_count_once(offline):
    a = Paper("First paper with everything", doi="10.1/a", snippet=SRC)
    b = Paper("Second paper with half of it", doi="10.1/b", snippet=" ".join(SRC.split()[:25]))
    s = summarise(go(DOC, [a, b]))
    assert s.matched == len(tokenize(SRC)) and len(s.items) == 1


def test_quoted_text_is_not_counted(offline):
    r = go(DOC.replace(SRC, "“" + SRC + "”"), [Paper("Matching", doi="10.1/a", snippet=SRC)])
    assert summarise(r).matched == 0


def test_fixed_policy_runs(offline):
    assert go(DOC, [Paper("Matching", doi="10.1/a", snippet=SRC)], policy="fixed").hits


def test_alignment_survives_word_swaps_and_ignores_unrelated_text():
    w = SRC.split()
    for i in range(4, len(w), 7):
        w[i] = "replaced"
    a = tokenize(" ".join(w))
    spans = Index(a).align(tokenize(SRC))
    assert sum(s.matched for s in spans) >= 0.75 * len(a)
    assert Index(a).align(tokenize(FILL)) == []


def test_html_in_titles_and_text_is_escaped(offline):
    bad = "<script>alert(1)</script>"
    r = go(DOC.replace("Drones", bad + " Drones"), [Paper("<img src=x onerror=alert(1)> T", doi="10.1/a", authors=bad, snippet=SRC)])
    out = page(r, summarise(r))
    assert "<script" not in out and "<img" not in out


def test_unreadable_inputs(tmp_path):
    p = tmp_path / "x.rtf"
    p.write_text("hello")
    with pytest.raises(ValueError):
        read(str(p))
    with pytest.raises(ValueError):
        run(from_text(""), Config(paraphrase=False), engines=[])


def test_tex_and_docx(tmp_path):
    t = tmp_path / "a.tex"
    t.write_text(r"\documentclass{x}\title{Sparse coding with greedy pursuit methods}\begin{document}\begin{abstract}" + SRC + r"\end{abstract} We cite \cite{a} and $x=1$. " + FILL
                 + r"\begin{thebibliography}{9}\bibitem{a} A. Bee, Title of paper one is here, 2001.\bibitem{b} C. Dee, Title of paper two is here, 2002.\bibitem{c} E. Eff, Title of paper three is here, 2003.\end{thebibliography}\end{document}")
    m = read(str(t))
    assert m.title == "Sparse coding with greedy pursuit methods" and len(m.references) == 3 and "\\" not in m.body and "thebibliography" not in m.references[-1]
    import docx
    d = docx.Document()
    d.add_heading("A title that has five words", 0)
    d.add_paragraph("Abstract")
    d.add_paragraph(SRC)
    d.save(tmp_path / "a.docx")
    m = read(str(tmp_path / "a.docx"))
    assert m.title.startswith("A title") and "Orthogonal matching pursuit" in m.body


def test_queries():
    ms = from_text(DOC)
    p = next(p for p in ms.passages if "orthogonal" in p.text.lower())
    assert phrases(ms, p, 1, length=6)[0].lower() in " ".join(ms.body.lower().split())
    assert keywords(ms, p, 8)


# ---- engines whose live service was not reachable during development: parsing checked on documented response shapes
class Fake:
    def __init__(self, body):
        self.body, self.calls = body, []

    def get(self, url, params=None, **k):
        params = params or k.get("body")
        self.calls.append((url, params))
        return self.body


def test_openalex_parsing(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "k")
    f = Fake(json.dumps({"results": [{"id": "https://openalex.org/W1", "doi": "https://doi.org/10.1/X", "title": "T", "publication_year": 2020,
        "authorships": [{"author": {"display_name": "Ann Bee"}}], "ids": {"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/123"},
        "best_oa_location": {"pdf_url": "https://arxiv.org/pdf/2001.00001v2", "landing_page_url": "https://arxiv.org/abs/2001.00001v2"}, "locations": None}]}).encode())
    p = OpenAlex(f).phrases(["one two three"])[0]
    assert (p.doi, p.pmcid, p.arxiv) == ("10.1/x", "PMC123", "2001.00001")
    assert f.calls[0][1]["search.exact"] == '"one two three"' and f.calls[0][1]["api_key"] == "k"


def test_semantic_scholar_parsing():
    f = Fake(json.dumps({"data": [{"snippet": {"text": "some text"}, "paper": {"corpusId": "9", "title": "T", "authors": ["Ann Bee"],
        "openAccessInfo": {"disclaimer": "Notice: available at https://arxiv.org/abs/2001.00001, which is subject to"}}}]}).encode())
    p = SemanticScholar(f).keywords(["a", "b"])[0]
    assert p.arxiv == "2001.00001" and p.snippet == "some text"


def test_arxiv_parsing():
    f = Fake(b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2001.00001v3</id><published>2020-01-01T00:00:00Z</published><title>A  B</title><author><name>Ann Bee</name></author></entry></feed>')
    p = Arxiv(f).keywords(["a", "b", "c", "d"])[0]
    assert (p.arxiv, p.year, p.title) == ("2001.00001", "2020", "A B")


def test_jats_text_drops_citations_and_tables():
    x = b"<article><body><p>We follow [<xref ref-type='bibr'>1</xref>] closely.</p><table-wrap><p>cell</p></table-wrap></body></article>"
    assert jats_text(x) == "We follow closely."


def test_standard_statements_are_not_counted(offline):
    t = "All authors listed have made a substantial, direct, and intellectual contribution to the work and approved it for publication."
    r = go(DOC.replace(SRC, t), [Paper("Heart", doi="10.1/a", snippet=t)])
    assert summarise(r).matched == 0


def test_budget_grows_with_length_and_depth(offline):
    b = lambda doc, d: Session(from_text(doc), Config(paraphrase=False, depth=d), engines=[]).budget
    assert b(DOC, "quick") == 0 < b(DOC, "standard") < b(DOC, "deep")
    assert b(DOC.replace(SRC, SRC + FILL * 5), "standard") > b(DOC, "standard")


def test_every_passage_belongs_to_exactly_one_block(offline):
    for n in range(1, 30):
        doc = "Title of a paper here\nAbstract\n" + " ".join(FILL.split(". ")[k % 12].rstrip(".") + "." for k in range(2 * n + 4))
        S = Session(from_text(doc), Config(paraphrase=False), engines=[])
        ids = [p.i for b in S.blocks for p in b]
        assert ids == [p.i for p in S.ms.passages if p.risk > 0.25 * (p.t1 - p.t0)]


def test_words_split_across_lines_are_rejoined():
    from passagetrace.text import _clean
    assert _clean("progres-\n\nsive and disor\ufffe\nder and co\u2010\nding") == "progressive and disorder and coding"


# ---- version 2
def _index_reply(text, meta, cnt=1):
    return json.dumps({"cnt": cnt, "documents": [{"doc_ix": 7, "blocked": False, "spans": [[text[:40], None], [text[40:], "0"]], "metadata": json.dumps(meta)}]}).encode()


def test_open_index_keeps_source_and_skips_common_phrases():
    from passagetrace.sources import OpenIndex
    a = {"path": "redpajama-arxiv/x.gz", "metadata": {"id": "h", "metadata": {"arxiv_id": "2002.03427", "url": "https://arxiv.org/abs/2002.03427"}}}
    p = OpenIndex(Fake(_index_reply(SRC, a))).phrases(["orthogonal matching pursuit selects the"])[0]
    assert p.arxiv == "2002.03427" and p.text == SRC and p.kind == "paper"
    w = {"path": "cc_en_head/x.gz", "metadata": {"id": "https://www.uni.edu/~x/notes.html", "metadata": {}}}
    assert OpenIndex(Fake(_index_reply(SRC, w))).phrases(["x"])[0].link == "https://www.uni.edu/~x/notes.html"
    assert OpenIndex(Fake(_index_reply(SRC, w, cnt=500))).phrases(["x"]) == []


def test_full_copy_is_reported_not_counted(offline):
    ms = from_text(DOC)
    r = go(DOC, [Paper("Something else completely different here", doi="10.1/a", snippet=ms.body)])
    s = summarise(r)
    assert s.overall == 0 and r.copies and "Another copy of this manuscript" in page(r, s)


@pytest.fixture
def site():
    import http.server, threading
    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers["User-Agent"]))
            body = {"/robots.txt": b"User-agent: *\nDisallow: /private\nCrawl-delay: 1\n", "/open": b"<html><script>x</script><body>Hello   open page</body></html>",
                    "/private/a": b"<html>secret</html>"}.get(self.path)
            if self.path == "/away":
                self.send_response(302); self.send_header("Location", "https://www.academia.edu/x"); self.end_headers(); return
            self.send_response(200 if body else 403); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(body or b"")

        def log_message(self, *a):
            pass
    s = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}", seen
    s.shutdown()


def test_crawler_obeys_robots_identifies_itself_and_waits(site):
    import time
    from passagetrace.crawl import Crawler, Refused
    base, seen = site
    c = Crawler(check_address=False)
    assert c.fetch(base + "/open") == "Hello open page"
    t = time.time()
    c.fetch(base + "/open")
    assert time.time() - t > 0.9
    with pytest.raises(Refused):
        c.fetch(base + "/private/a")
    assert "/private/a" not in [p for p, _ in seen] and all("PassageTrace" in a for _, a in seen)
    for u in ("/blocked", "/away"):
        with pytest.raises(Refused):
            c.fetch(base + u)
    with pytest.raises(Refused):
        Crawler().fetch(base + "/open")  # private addresses are never opened


def test_ssrn_and_academia_are_links_only(offline):
    from passagetrace.crawl import Crawler, Refused
    for u in ("https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1", "https://iiitd.academia.edu/x"):
        with pytest.raises(Refused):
            Crawler().fetch(u)
    lib = Library([])
    lib.phrases = lambda ps, n=8: [Paper("A paper on SSRN about pursuit", id="u", url="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1", kind="web page")]
    r = run(from_text(DOC), Config(paraphrase=False), engines=[lib])
    assert [p.title for p in r.links] == ["A paper on SSRN about pursuit"] and "Pages to check yourself" in page(r, summarise(r))


def test_core_hal_ads_parsing(monkeypatch):
    from passagetrace.sources import ADS, CORE, HAL
    for k in ("CORE_API_KEY", "ADS_API_TOKEN"):
        monkeypatch.setenv(k, "k")
    long = "word " * 300
    p = CORE(Fake(json.dumps({"results": [{"id": 5, "title": "T", "doi": "10.1/x", "authors": [{"name": "Bee, Ann"}], "fullText": long, "downloadUrl": "https://core.ac.uk/download/5.pdf"}]}).encode())).phrases(["a b"])[0]
    assert p.text.startswith("word word") and p.link == "https://doi.org/10.1/x"
    p = HAL(Fake(json.dumps({"response": {"docs": [{"title_s": ["T"], "fileMain_s": "https://hal.science/hal-1/document", "uri_s": "https://hal.science/hal-1"}]}}).encode())).phrases(["a b"])[0]
    assert p.pdf.endswith("/document")
    p = ADS(Fake(json.dumps({"response": {"docs": [{"title": ["T"], "identifier": ["arXiv:2301.00001"]}]}}).encode())).phrases(["a b"])[0]
    assert p.arxiv == "2301.00001"


def test_web_hits_are_recognised_and_link_only_sites_are_not_copied():
    from passagetrace.sources import Exa, Parallel, from_url, open_paper
    e = Exa(Http())
    e.mcp.call = lambda *a: "Title: [2301.00001] A paper | arXiv\nURL: https://arxiv.org/abs/2301.00001v2\nText: some words\n\nTitle: Notes\nURL: https://uni.edu/n.html\nText: other"
    a, b = e.sentences(["q"])
    assert (a.arxiv, a.title, a.kind) == ("2301.00001", "A paper", "paper") and (b.link, b.kind) == ("https://uni.edu/n.html", "web page")
    asked = []

    class Store:
        def copy(self, u):
            asked.append(u)
            return ""
    open_paper(from_url("https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1", "T", "snip", "Exa"), Http(), None, Store())
    assert asked == []


def test_quick_check_covers_every_passage(offline):
    r = go(DOC, [], depth="quick")
    assert r.status == "SWEEP DONE" and r.unprobed == 0


def test_pdfs_can_be_read_from_many_threads():
    from concurrent.futures import ThreadPoolExecutor
    import pypdfium2 as pdfium, io
    from passagetrace.text import pdf_text
    d = pdfium.PdfDocument.new()
    for _ in range(30):
        d.new_page(600, 800)
    b = io.BytesIO()
    d.save(b)
    with ThreadPoolExecutor(8) as ex:
        assert len(list(ex.map(pdf_text, [b.getvalue()] * 60))) == 60


def test_repository_page_of_this_manuscript_is_left_out(offline):
    p = Paper("Web page at uni.edu", id="u", url="https://uni.edu/p", kind="web page")
    p.text = "University portal. Drones for inspecting turbine blades at sea. " + SRC
    r = go(DOC, [p])
    lib = Library([])
    lib.phrases = lambda ps, n=8: [p]
    r = run(from_text(DOC), Config(paraphrase=False), engines=[lib])
    assert not r.hits and [x.id for x in r.own] == ["u"]


def test_core_query_uses_no_fulltext_field_and_unkeyed_services_are_not_logged(offline, monkeypatch):
    from passagetrace.sources import ADS, CORE
    f = Fake(b'{"results": []}')
    CORE(f).phrases(["a b", "c d"])
    CORE(f).keywords(["a", "b", "c", "d"])
    assert [c[1]["q"] for c in f.calls] == ['"a b" OR "c d"', "(a OR b OR c) AND (d)"]
    monkeypatch.delenv("ADS_API_TOKEN", raising=False)
    r = run(from_text(DOC), Config(paraphrase=False), engines=[ADS(Http())])
    assert not [q for q in r.queries if q[0] == "NASA ADS"]


def test_core_papers_open_through_arxiv_copy_or_core_api(monkeypatch):
    from passagetrace.sources import CORE, open_paper
    monkeypatch.setenv("CORE_API_KEY", "k")
    x = {"id": 1, "title": "T", "downloadUrl": "https://core.ac.uk/download/55.pdf", "fullText": "Not available for public API users.", "abstract": "abs"}
    a = CORE(Fake(json.dumps({"results": [dict(x, identifiers=[{"identifier": "2401.12469", "type": "arxiv_id"}])]}).encode())).phrases(["a b"])[0]
    assert a.arxiv == "2401.12469"
    b = CORE(Fake(json.dumps({"results": [x]}).encode())).phrases(["a b"])[0]
    f = Fake(b"no pdf")
    open_paper(b, f)
    assert f.calls[0][0] == "https://api.core.ac.uk/v3/outputs/55/download" and b.access == "snippet only"


# ---- version 3: citations and the judge
REFS5 = "\n".join(f"[{i}] {a}, {t}, IEEE Trans. Signal Process., vol. {i + 50}, {y}." for i, (a, t, y) in enumerate([
    ("D. Donoho", "Compressed sensing", 2006), ("E. Candes and T. Tao", "Near-optimal signal recovery from random projections", 2006),
    ("J. Tropp and A. Gilbert", "Signal recovery from random measurements", 2007), ("M. Aharon and M. Elad", "An algorithm for overcomplete dictionaries", 2006),
    ("S. Ravishankar and Y. Bresler", "Learning sparsifying transforms", 2013)], 1))
CITES = "(Donoho, 2006; Candes and Tao, 2006; Tropp and Gilbert, 2007; Aharon et al., 2006; Ravishankar and Bresler, 2013; see also van der Berg, 2011)"


@pytest.mark.parametrize("head", ["References", "REFERENCES", "Works consulted", "Sources", ""])
def test_shared_reference_list_never_counts(offline, head):
    doc = f"Drones for inspecting turbine blades at sea\nAbstract\n{FILL}\n{head}\n{REFS5}\n"
    r = go(doc, [Paper("Rural lending", doi="10.1/a", snippet="Banks lend. " + REFS5)])
    assert len(r.ms.references) == 5 and summarise(r).matched == 0


def test_shared_citation_string_never_counts(offline):
    r = go(DOC.replace(SRC, "Sparse recovery is well studied " + CITES + "."), [Paper("Survey", doi="10.1/a", snippet="Many considered this " + CITES + ".")])
    assert summarise(r).matched == 0
    assert from_text(DOC + " (as shown for the 2006 harvest in northern districts, where farmers kept careful records)").cites == []


def test_numbered_method_steps_are_not_mistaken_for_references():
    steps = "\n".join(f"{i}. Mix the reagent with water and wait until the solution clears completely." for i in range(1, 9))
    m = from_text(f"Title of a paper here\nAbstract\n{FILL}\n{steps}\n")
    assert m.references == [] and "reagent" in m.body


def _judged(doc, papers, p, **k):
    from passagetrace.judge import judge_all
    from passagetrace.report import matches
    r = go(doc, papers, **k)
    s = summarise(r)
    s.judged, s.judge = matches(r, s), "test/model"
    judge_all(list(s.judged.values()), lambda items: [p] * len(items))
    return r, s


def test_judge_splits_the_raw_figure_without_changing_it(offline):
    src = [Paper("Pursuit in another paper altogether", doi="10.1/a", snippet=SRC)]
    r, hot = _judged(DOC, src, 0.9)
    _, cold = _judged(DOC, src, 0.1)
    assert hot.overall == cold.overall == pytest.approx(hot.attention) and cold.attention == 0
    assert [m.label for m in hot.judged.values()] == ["uncredited_copy"] and [m.label for m in cold.judged.values()] == ["standard"]
    out = page(r, hot)
    assert "Copied without credit" in out and "may be copied from others" in out
    assert to_json(r, hot)["sources"][0]["matches"][0]["needs_attention"] is True


def test_unsure_judge_errs_towards_showing(offline):
    _, s = _judged(DOC, [Paper("Pursuit in another paper altogether", doi="10.1/a", snippet=SRC)], 0.5)
    assert [m.label for m in s.judged.values()] == ["unclear"] and s.attention > 0


def test_credit_is_recognised_next_to_the_passage(offline):
    src = [Paper("Matching pursuit revisited for sparse coding", doi="10.1/a", authors="B Someone", snippet=SRC)]
    for cite, want in (("[1].", "credited_copy"), ("[1]-[3].", "credited_copy"), ("(Someone, 2001).", "credited_copy"), ("[2].", "uncredited_copy"), ("", "uncredited_copy")):
        _, s = _judged(DOC.replace(SRC, SRC + " " + cite), src, 0.9)
        assert [m.label for m in s.judged.values()] == [want], cite


def test_same_author_is_labelled_and_not_in_attention(offline):
    _, s = _judged(DOC.replace("A. Writer", "Bina Someone"), [Paper("Pursuit in another paper altogether", doi="10.1/a", authors="Someone B", snippet=SRC)], 0.9)
    assert [m.label for m in s.judged.values()] == ["own_copy"] and s.attention == 0


def test_report_without_judge_says_so(offline):
    r = go(DOC, [Paper("Pursuit in another paper altogether", doi="10.1/a", snippet=SRC)])
    s = summarise(r)
    s.judge_note = "GPU allowance used."
    assert "The judge did not run" in page(r, s) and to_json(r, s)["needs_attention_percent"] is None


def test_self_test_counts():
    from passagetrace.judge import examples, self_test
    X = examples()
    t = self_test(lambda items: [1.0] * len(items))
    assert t["n"] == len(X) and t["right"] == sum(x["label"] for x in X)


def test_own_pages_without_an_author_list_are_recognised():
    from passagetrace.sources import clean_title
    from passagetrace.text import author_names, names_in

    front = "Sequential Things SHALINI SHARMA, Some Institute of Technology ANGSHUL MAJUMDAR, Some Institute. shalinis@x.ac.in, angshul@x.ac.in"
    names = author_names(front)
    assert "Shalini Sharma" in names and "Angshul Majumdar" in names
    assert names_in("A Thesis BY Shalini Sharma PhD18011", names) and names_in("Sharma, Shalini; Other, Name", names)
    assert names_in("Shalini Sharmaa,*, Victor Elvira", names)
    assert not names_in("Priya Sharma and Some Institute of Technology", names)
    assert clean_title("(PDF) Sequential Things") == clean_title("Sequential Things (pdf) | Paperity") == clean_title("Sequential Things - ScienceDirect") == "Sequential Things"
    assert clean_title("Mid-Range - a study") == "Mid-Range - a study"


def test_tables_of_numbers_are_not_called_standard_wording():
    from passagetrace.judge import Match, decide, numeric

    t = "WIPRO.BO -24.56 -29.14 -27.81 -47.74 AAPL 18.1 0 12.92 0 AMZN -12.7 30.64 -20.85 -0.15"
    assert numeric(t) and not numeric("We trained for 50 epochs with a rate of 0.01 on 185 stocks from 1998 to 2019 in all.")
    assert decide(Match("exact", t, t, False, False, False), 0.1).label == "same_numbers"
    assert decide(Match("exact", t, t, True, False, False), 0.1).label == "own_numbers"


def test_publisher_notices_are_standard():
    from passagetrace.text import standard

    assert standard("Permission to make digital or hard copies of all or part of this work " + "is granted " * 45)
    assert not standard("We describe a method. " * 30 + "Permission to make digital or hard copies")


def test_own_uncited_reuse_is_a_headline_figure(offline):
    doc = DOC.replace("A. Writer", "Anna Writer\nanna@uni.edu")
    r, s = _judged(doc, [Paper("Pursuit in another paper altogether", doi="10.1/a", authors="Anna Writer", snippet=SRC)], 0.9)
    assert s.attention == 0 and s.uncited_own == pytest.approx(s.overall)
    assert "own earlier work, not cited" in page(r, s) and "Reuse of the authors" in page(r, s)
    _, s = _judged(doc, [Paper("Matching pursuit revisited for sparse coding", doi="10.1/a", authors="Anna Writer", snippet=SRC)], 0.9)
    assert s.uncited_own == 0  # it is in the reference list


def test_supplied_files_are_compared(offline, tmp_path):
    f = tmp_path / "mine.txt"
    f.write_text("A paper only I can open\nAbstract\n" + "The museum opened a new wing for ancient pottery last spring. " * 8 + SRC)
    r = go(DOC, [], files=[str(f), str(tmp_path / "gone.pdf")])
    assert summarise(r).matched >= len(tokenize(SRC)) and any("gone.pdf" in p for p in r.problems)


def test_a_closed_page_is_replaced_by_its_open_copy(offline):
    class Repo(Library):
        def titles(self, ts):
            return [Paper("Pursuit in another paper altogether", doi="10.1/a", text="Intro. " + SRC)] if any("Pursuit" in t for t in ts) else []

    shut = Paper("(PDF) Pursuit in another paper altogether", url="https://www.researchgate.net/publication/1", kind="web page", snippet=" ".join(SRC.split()[:16]))
    class Web(Repo):
        def phrases(self, ps, n=8):
            return [shut]
    r = run(from_text(DOC), Config(paraphrase=False), engines=[Web([])])
    assert summarise(r).matched >= len(tokenize(SRC)) - 2 and not r.links and len(r.hits) == 1


def test_a_brief_refusal_is_waited_out(monkeypatch):
    import passagetrace.sources as so
    h, n = Http(), []
    class R:
        def __init__(self, c): self.status_code, self.headers = c, {"retry-after": "2"}
        def iter_content(self, k): return [b"ok"]
    monkeypatch.setattr(so.time, "sleep", lambda s: None)
    monkeypatch.setattr(h.s, "request", lambda *a, **k: (n.append(1), R(429 if len(n) < 4 else 200))[1])
    assert h.get("https://eutils.ncbi.nlm.nih.gov/x", tries=1) == b"ok" and not h.missed


def test_a_copy_of_the_authors_paper_on_any_site_is_theirs():
    from passagetrace.sources import clean_title, from_url
    t = "On the choice of things and other transforms: An experimental study"
    assert clean_title(t + ": Image Communication: Vol 27, No 9") == t == clean_title(t + " | Academia")
    assert clean_title("Robustness: a study: of three parts") == "Robustness: a study: of three parts"
    p = from_url("https://x.example.com/doi/10.1016/j.image.2012.08.002?a=1", t, "words", "Exa")
    assert p.doi == "10.1016/j.image.2012.08.002" and p.kind == "web page" and p.id.startswith("https://x.example.com")


def test_names_in_the_byline_are_confirmed_by_a_matching_paper(offline):
    doc = DOC.replace("A. Writer", "Angela Q. Writer and Tom Other")
    r = go(doc, [Paper("Pursuit in another paper altogether", doi="10.1/a", authors="Writer A, Stranger B", snippet=SRC),
                 Paper("The same text on some page", id="p", kind="web page", snippet="Angela Writer, 2003. " + SRC + " More words that only this page has about the greedy pursuit.")])
    assert r.names == ["Angela Writer"]
    assert all(i.same_author for i in summarise(r).items)


def test_reference_heading_in_the_singular():
    m = from_text(DOC.replace("\nReferences\n", "\nREFERENCE\n"))
    assert len(m.references) == 3 and "Someone" not in m.body


def test_checks_side_by_side_share_each_hosts_pace(monkeypatch):
    import threading, time
    h = [Http() for _ in range(4)]
    at = []
    class R:
        status_code, headers = 200, {}
        def iter_content(self, k): return [b"ok"]
    for x in h:
        x.spacing = {"one.example.com": 0.05}
        monkeypatch.setattr(x.s, "request", lambda *a, **k: (at.append(time.time()), R())[1])
    T = [threading.Thread(target=lambda x=x: [x.get("https://one.example.com/a") for _ in range(4)]) for x in h]
    [t.start() for t in T], [t.join() for t in T]
    at.sort()
    assert len(at) == 16 and at[-1] - at[0] >= 0.05 * 15 * 0.95


def test_a_users_key_is_used_and_never_shown(offline, monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "apps-own-key")
    cfg = Config(paraphrase=False, openalex_key="visitors-secret-key")
    s = Session(from_text(DOC), cfg)
    k = [e.key for e in s.engines if e.name == "OpenAlex"]
    assert k == ["visitors-secret-key"] and "visitors-secret" not in repr(cfg)
    r = run(from_text(DOC), cfg, engines=[Library([]), next(e for e in s.engines if e.name == "OpenAlex")])
    assert "visitors-secret" not in page(r, summarise(r)) + json.dumps(to_json(r, summarise(r))) + repr(r.problems)
    assert [e.key for e in Session(from_text(DOC), Config()).engines if e.name == "OpenAlex"] == ["apps-own-key"]
