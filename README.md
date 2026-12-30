# PassageTrace

An open-source plagiarism checker you can run yourself. Give it a manuscript and an agent goes out, live, to find papers that share text with it. A language model then says what each match is: standard wording, the author's own earlier writing, or text that may be copied from someone else.

- **Live search, no database.** It searches preprints, journals, university repositories and the web when you ask, not a stored collection.
- **Free.** Every service it uses has a free tier, and it works with no keys at all. More keys find more papers.
- **Your model, your machine.** The judge runs locally or on any server you point it to.

Try it in a browser first: https://huggingface.co/spaces/Angshul/passagetrace

## Install

```bash
pip install "passagetrace[api] @ git+https://github.com/AngshulMajumdar/PassageTrace.git"
```

Python 3.10 or later. Add `llm` (`passagetrace[api,llm]`) to run the judge with PyTorch on your own GPU.

## Set up the language model

Choose one. Without a judge you still get the full report, just without labels.

| | how | needs |
|---|---|---|
| On your GPU | `--judge local` | the `llm` extra; a 24 GB GPU for the default `Qwen/Qwen3.5-9B`. For less, add `--model Qwen/Qwen3.5-4B` |
| A model server | `--judge http://localhost:8080/v1 --model NAME` | any server with an OpenAI-style chat API that returns `logprobs`. Tested with llama.cpp and a 4-bit `Qwen3.5-4B`, which got 37 of the 38 examples right with no GPU, at about 13 seconds a question |

`JUDGE`, `JUDGE_MODEL` and `JUDGE_API_KEY` set the same things in the environment. To see how good your choice is:

```bash
passagetrace test-judge --judge http://localhost:8080/v1 --model NAME
```

It scores 38 labelled examples, or your own JSON file of `{"kind": "exact"|"reworded", "label": 0|1, "a": ..., "b": ...}`.

## Use it

### Command line

```bash
passagetrace check paper.pdf --judge local -o report.html
passagetrace check 2301.00001 --depth quick          # an arXiv number or an https link works too
```

It writes `report.html` for reading and `report.json` for programs.

### Web API

```bash
passagetrace serve --judge local                     # http://127.0.0.1:8000, documentation at /docs
```

A check takes from 4 to 15 minutes, so it runs as a job:

```bash
curl -F manuscript=@paper.pdf -F depth=standard http://127.0.0.1:8000/v1/checks
# {"id": "3f2c...", "status": "waiting", ...}
curl http://127.0.0.1:8000/v1/checks/3f2c...          # progress, then the result
curl http://127.0.0.1:8000/v1/checks/3f2c.../report   # the report as a web page
```

| request | what it does |
|---|---|
| `POST /v1/checks` | start a check. Form fields: `manuscript` (file) or `link`; optional `depth` (`quick`, `standard`, `deep`), `exclude` (one per line), `compare_with` (files), `web`, `paraphrase`. Header `X-OpenAlex-Key` uses a caller's own key |
| `GET /v1/checks/{id}` | status, progress and, when done, the result |
| `GET /v1/checks/{id}/report` | the report as HTML |
| `DELETE /v1/checks/{id}` | forget a finished check |
| `POST /v1/judge` | the language model alone: label pairs of text you already have |
| `GET /v1/health` | version and model |

The judge by itself:

```bash
curl http://127.0.0.1:8000/v1/judge -H "Content-Type: application/json" \
  -d '{"pairs": [{"manuscript": "text from the manuscript", "source": "the matching text", "same_author": false}]}'
# [{"label": "Copied without credit", "needs_attention": true, "score": 0.94, "why": "..."}]
```

The server listens on your computer only. To open it to others, set `PASSAGETRACE_TOKEN`; every request must then send `Authorization: Bearer <token>`. Checks are kept in memory and are gone when the server stops.

### Python

```python
from passagetrace import check_manuscript, load_judge

report = check_manuscript("paper.pdf", depth="standard", judge=load_judge("local"), exclude=["10.1234/my.preprint"])
print(report.data["overlap_percent"], report.data["needs_attention_percent"])
open("report.html", "w", encoding="utf-8").write(report.html)
```

## Free keys

None is required. Set them in the environment to find more, above all papers from 2023 onwards. Add no payment card to these accounts and nothing can be billed.

| variable | service |
|---|---|
| `OPENALEX_API_KEY` | https://openalex.org/settings/api |
| `CORE_API_KEY` | https://core.ac.uk/services/api |
| `EXA_API_KEY` | https://dashboard.exa.ai |
| `PARALLEL_API_KEY` | https://platform.parallel.ai |
| `NCBI_API_KEY` | https://www.ncbi.nlm.nih.gov/account/ |
| `ADS_API_TOKEN` | https://ui.adsabs.harvard.edu/user/settings/token |

## How it works

1. **Read** the manuscript, set the reference list aside, and cut the text into passages of about 45 words.
2. **Sweep.** Search exact phrases from every passage in full-text indexes and, unless the depth is `quick`, a sentence from each on the live web.
3. **Dig.** [FGAO](https://github.com/AngshulMajumdar/FGAO) decides where to search next. Each block of passages is a goal, valued by how much of its text is already traced to a source; FGAO picks the action with the best expected gain for its cost and learns from what each search finds.
4. **Align** every document found with the whole manuscript. A match needs at least 12 words, almost all in the same order. Reworded passages are found by meaning and shown separately, never counted.
5. **Judge.** The model answers one two-way question per match: standard wording, or wording specific to one paper? Each question is asked twice with the answers swapped, and the scores are averaged. Shared authors and nearby citations are checked by rule.

The judge never changes the raw overlap figure.

## What to know before relying on it

- It is not iThenticate, and its percentage is not comparable with an iThenticate score. It cannot open subscription journals.
- A low figure does not prove originality, and overlap is not misconduct. The judge can be wrong: read both sides.
- In tests with passages planted in real papers it found 14 of 16 copied passages. Paraphrase is much harder to find, and more of it is missed.
- Phrases and single sentences from the manuscript go to public search services. The report lists everything that was sent. For a confidential manuscript use `--no-web`, which leaves out the two web search services.
- The crawler names itself, obeys `robots.txt`, and never opens sites that forbid programs, such as ResearchGate and Academia.edu. Download those papers yourself and pass them with `--compare-with`.

## Tests

```bash
pip install -e ".[api,dev]"
pytest
```

The tests need no network and no model.

## Licence

[AGPL-3.0](LICENSE). You may use, change and share it. If you run a changed version as a service, you must offer its source code to the people who use it.
