# SoMem implementation plan

## Milestones

| # | Milestone | Main modules | Exit criterion |
|---|-----------|--------------|----------------|
| M1 | Workspace + Source + Topic format + validator + staged install | `config`, `markdown`, `source`, `workspace`, `edits`, `validator` | validator has one failing test per rule; staged edits roll back; Source immutability tests pass |
| M2 | Writer loop (LLM client, agent loop, propose → validate → install → retry, reorg, probe) | `llm`, `agent`, `prompts`, `writer`, `logs` | scripted-LLM tests: accept, reject+retry, max-retry give-up, reorganization |
| M3 | Derived views (Graph, Timeline, Recent, inventory) | `views` | golden-file tests |
| M4 | Reader (BM25, embeddings, tools, memory_search, read-only shell) | `search`, `tools`, `reader` | read-only enforcement tests, search tests, scripted Reader test |
| M5 | CLI | `cli` | `init/ingest/ask/reorganize/inspect/validate/rebuild` smoke tests |
| M6 | Integration test + demo + README | `tests/test_integration_reading_group.py`, `examples/` | reading-group scenario passes end to end |

(M3 is small and the Writer's install step needs it, so views land with M2 in practice; they get their own golden tests.)

## Where the spec is silent: defaults chosen (all configurable in `somem.toml`)

| Gap | Default | Config key |
|-----|---------|-----------|
| Session input format | JSON `{"date": "...", "messages": [{"speaker","text","time"?}]}`; also plain text `Speaker: text` lines with optional `Date:` header | — |
| Session numbering | Runtime assigns `D1, D2, …` in ingest order; message index starts at 1 | — |
| Source storage | `source/D<n>.md` (human-readable, text in fenced block) + `source/manifest.jsonl` (canonical, append-only, per-record SHA-256 and per-file SHA-256); digest of manifest kept in `.somem/state.json` | — |
| Observed timestamp | message `time` → session `date` → ingest wall clock (UTC) | — |
| Workspace layout | `source/`, `topics/` (Core = `topics/core.md`), `timeline/`, `views/` (`relations.json`, `recent.json`, `recent.md`, `inventory.txt`), `.somem/` (state, unit registry, logs, cache, staging) | `core_path` |
| What counts as a memory unit | Every Markdown block in a Topic file that is not a heading, footnote definition, HTML comment, or blank | — |
| Missing paragraph IDs | Runtime auto-assigns IDs to new paragraphs before validation (duplicates/malformed IDs still reject) | `validation.auto_assign_ids = true` |
| ID generation | `sha256(seed:session:counter:text)[:8]`, re-hashed on collision → deterministic | `seed` |
| Footnote labels | Agent may use any label; normalization renumbers per file to `e1, e2, …` in order of first use; definitions go at end of file | — |
| Footnote definition grammar | `[^label]: Time: <T>; Sources: D1:1, D2:3` — `Time` optional, `Sources` required and non-empty | `validation.require_time = false` |
| Allowed time precision | `YYYY`, `YYYY-MM`, `YYYY-MM-DD` (calendar-validated) | `validation.allowed_precisions` |
| "Statement" for a Timeline entry | Text between the previous footnote marker (or paragraph start) and this marker, links reduced to their text | — |
| Link syntax | `[text](relative/path.md#^id)` or same-file `[text](#^id)`; validity = target ID exists in workspace; wrong path is *repaired*, not rejected | — |
| Order of install steps | apply edits to stage → normalize → repair links → validate → atomic swap → rebuild views | — |
| Core size measure | approx tokens = ceil(chars / 4) (no tokenizer dependency) | `core.max_tokens = 1500`, `core.chars_per_token = 4` |
| Edit-proposal format | JSON list of ops: `create_file`, `write_file`, `delete_file`, `move_file`, `upsert_paragraph`, `delete_paragraph`, `move_paragraph`, `merge_paragraphs` | — |
| Writer/Reader tool calling | Provider-agnostic JSON protocol in plain text (`{"tool":…,"args":…}` / final `{"edits":…}` or `{"answer":…}`); works with any chat model incl. local ones | — |
| Writer turn cap | 12 tool turns per attempt | `writer.max_turns` |
| Writer retries after rejection | 3 | `writer.max_retries` |
| Writer prefetch | top-5 BM25 Topic hits for the new session included in initial context | `writer.prefetch_k` |
| Reorganization period | every 5 sessions; 0 disables. "Changed since last pass" = file hash differs from snapshot taken at last pass | `reorg.every_n_sessions` |
| Post-write probe | off; when on: LLM writes 1 Q/A about the session → Reader answers → LLM judge → targeted repair Writer run on failure | `probe.enabled` |
| Reader turn cap | 20 | `reader.max_turns` |
| Recent K | 20 | `reader.recent_k` |
| Search results per call | 8 | `search.top_k` |
| Embedding backend | `hashing` (offline, deterministic char-n-gram hashing, 512 dims); alternatives: `openai`, `gemini`, `ollama` HTTP endpoints | `embedding.*` |
| Search units | Topic = one paragraph; Source = one message record; `date_range` matches Topic footnote times / Source observed time (prefix-overlap semantics for partial dates) | — |
| LLM defaults | temperature 0, seed passed where supported, max 4096 output tokens, 5 retries w/ exponential backoff on 429/5xx/timeouts, disk cache under `.somem/cache/llm` | `writer.llm.*`, `reader.llm.*` |
| Cost accounting | per-model USD price table in config (empty by default → cost reported as 0 / unknown) | `pricing` |
| Shell interface allow-list | `ls find rg grep cat sed head tail wc`; no redirects; pipes between allowed commands; `sed -i`, `find -exec/-delete/-fprint*` refused; paths confined to workspace | `reader.interface = "tools" | "memory_search" | "shell"` |
| Dependencies | stdlib only at runtime (HTTP via `urllib`); `pytest` for tests | — |
