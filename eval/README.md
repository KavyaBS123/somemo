# LoCoMo evaluation harness

Compares five systems on LoCoMo category 1–4 questions. All five use the same Reader model, and SoMem uses the same Writer, through one
OpenAI-compatible endpoint (NVIDIA by default). One fixed judge model scores every answer with the paper's LoCoMo prompt.

| System | What answers the question |
|---|---|
| `full_context` | Reader gets the whole conversation (all sessions, with dates) in one prompt |
| `bm25_rag` | One BM25 retrieval over Source turns (question as query), top-k turns, one Reader call |
| `dense_rag` | Same, with embedding retrieval (query/passage input types) |
| `somem` | SoMem Writer builds memory session by session; SoMem's tool-using Reader answers |
| `somem_no_topic` | SoMem's Reader over the same Source with no Topic, so no Core, Timeline, Graph or Recent views either. This is the paper's "w/o Topic" condition, which "restricts the Reader to Source records" |

BM25/dense retrieval uses SoMem's own `SearchIndex`, the same code and embeddings SoMem's Reader searches with,
pointed at a Source-only workspace.

## Setup

```bash
mkdir -p eval/data
curl -L -o eval/data/locomo10.json https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
cp eval/config.example.toml eval/config.toml      # then set [judge] model (and check [embedding] model)
python -m eval plan --config eval/config.toml     # offline: what will run, question counts, transcript size
```

`eval/data/`, `eval/cache/`, `eval/runs/` and `eval/config.toml` are git-ignored.

## Run, stop, resume

```bash
source ~/somem_live.sh                            # exports NVIDIA_API_KEY (and the judge's key if different)
python -m eval run --config eval/config.toml --run-dir eval/runs/pilot
python -m eval report --run-dir eval/runs/pilot   # rebuild CSVs + report.md offline at any time
```

- **Persistent cache** (`[run] cache_dir`, default `eval/cache/`, outside every workspace). Every LLM reply is
  stored under a hash of provider, model, URL, temperature, max tokens, seed, system prompt and messages.
  Embeddings are cached too. Rerunning, even into a new run directory, does not repeat a call. Source files are
  written with a fixed ingestion timestamp so SoMem's prompts are byte-identical across runs.
- **Daily quota**: HTTP 402, a 429 whose body or headers match `[quota] fatal_patterns`, or a `Retry-After` longer
  than `max_retry_after_s` stops the run immediately with exit code 75. Other 429s and 5xx are retried with
  backoff. How NVIDIA words a daily-quota 429 has not been checked against the live endpoint. The patterns are a
  heuristic, and the error message includes the response body so you can tune them.
- **Checkpoints**: answers, judgments and citation checks are appended to JSONL (fsync'd) as they finish. The
  SoMem workspace is snapshotted after every session, and an interrupted build resumes from the last snapshot.
  Rerun the same command to resume. A run directory refuses to resume if models, prompts, retrieval or SoMem
  settings changed (`--force-config` overrides). Adding systems, conversations or questions is allowed.
- `[run] on_error = "record"` logs a non-quota failure on one question and continues. Those questions are
  excluded from accuracy, listed as errors in the report, and retried on the next run. The default `stop` halts.

Suggested order: start with `limit_per_category = 3` for a cheap pilot, read `report.md`, then remove the limit.

## Outputs (in the run directory)

| File | Contents |
|---|---|
| `results.csv` | one row per (conversation, system, question): answer, label, status, Reader requests / cache hits / input & output tokens / latency, embedding requests, Reader turns, retrieved IDs, judge tokens |
| `summary.csv` | accuracy per system × category and overall, bootstrap CI, counts of judged / missing / error / unparsed |
| `paired.csv` | each system vs `somem` on shared questions: both / only-comparator / only-SoMem / neither, difference + CI |
| `costs.csv` | per-system mean and total requests, tokens, latency |
| `writer_metrics.csv` | per conversation: sessions accepted, proposals, validator rejection rate (+ by rule), wrong-citation rate, Core duplicates, Writer requests/tokens/latency |
| `report.md` | short report generated from the above; cells without data say `n/a` |
| `calls.jsonl` | every LLM call with its context (conversation, system, question, phase), cached flag, tokens, latency |
| `answers.jsonl`, `judgments.jsonl`, `citations.jsonl` | raw records, including the models' raw replies |

Latency and tokens for a cached call are the values measured when the call was first made, so reruns report
the same costs. Latency is wall-clock and includes retry backoff.

## Choices and their sources

From the paper (arXiv 2611.11929, Appendix B, Figure 5, Table 9):
- Judge prompt `prompts/locomo_judge.txt`: Figure 5, word for word, extracted from the PDF. Line breaks inside
  paragraphs and blank lines between them were rebuilt from the PDF layout. Typographic quotes and
  `Question:{question}` (no space) are kept as printed.
- Category 1–4 questions, micro-averaged overall accuracy, judge at temperature 0 (the paper used GPT-4o-mini).
- Paired percentile bootstrap with 10,000 samples and seed 20261031. **Difference:** the paper resampled
  *conversations*. Here, as requested, *questions* are resampled. With 1–2 conversations this ignores
  within-conversation correlation, so the intervals are optimistic. The report says so.

Ours (the paper does not specify them for LoCoMo):
- RAG top-k = 10 turns; one retrieval with the question as query; retrieved turns shown in chronological order.
- Baseline answer prompt `prompts/answer_v1.md`.
- No "question date" is given to any system (LoCoMo questions have none). Turns that share an image include the
  BLIP caption as `[shares an image: …]`.
- Writer metric definitions (module docstring of `writer_metrics.py`):
  - *rejection rate*: rejected Writer proposals / proposals.
  - *wrong-citation rate*: of the cited statements the judge model checks with `prompts/citation_judge_v1.md`,
    the share it finds unsupported by their cited Source records.
  - *Core duplicates*: Core paragraphs whose word set has Jaccard ≥ 0.8 with another Core or Topic paragraph.
- Embedding model default `nvidia/nv-embedqa-e5-v5` with `input_type` query/passage. This has not been checked
  against your key; change `[embedding] model` if it is unavailable.

## Auditing a workspace

```bash
python -m eval.audit_memory eval/runs/pilot/workspaces/conv-26/somem/mem --config eval/config.toml
python -m eval.audit_memory WORKSPACE --judge-model MODEL        # NVIDIA endpoint defaults
python -m eval.audit_memory WORKSPACE --no-judge                  # deterministic checks only, no calls
```

Prints a summary table plus the top items per section (`--show N`); `--json FILE` saves every item.
- **Writer log**: accepted and rejected proposals, rejection reasons by validator rule and by normalized
  message, attempts per Writer run, and sessions accepted first try / after retry / not accepted.
- **Citations**: one judge call per Topic paragraph (`prompts/audit_paragraph_v1.md`). For every footnote
  marker, the judge checks whether the cited Source messages support the claim and whether the footnote Time
  is the event date rather than the date it was mentioned.
  - Wrong-citation rate = unsupported / citations judged.
  - Citations to Source IDs that don't exist count as unsupported without a call.
  - Unparseable replies are excluded and counted.
- **Duplicates**: paragraph pairs in different files with identical word sets, or Jaccard ≥ `--dup-threshold`
  (0.8). `--include-same-file` also checks pairs within one file.
- **Core event details**: the same call classifies each Core paragraph as durable or event. A deterministic
  signal is shown next to it: a day-precision Time, or a date or relative-time phrase in the text.

Judge replies share the persistent cache, so reruns are free. A daily-quota 429 stops with exit code 75, and a
rerun continues from the cache. The workspace is only read.

This per-paragraph citation check is stricter than the harness's per-statement `wrong_citation_rate`, because it
also judges Time. The two use different prompts, so their numbers are not interchangeable.

## Tests

`tests/test_eval.py` (offline, fake transports): loader and date parsing, quota classification and
no-retry-on-quota, cache replay, label parsing, bootstrap, end to end over all five systems, stop-and-resume at
six points with no call repeated, config-change refusal, and a report with no data showing no numbers.
