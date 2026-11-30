# Prompts

The paper does not publish its prompts; these were written for this implementation. Every prompt is a versioned
Markdown file (`<name>_v<N>.md`); the version in use is selected in `somem.toml` (`writer.prompt`,
`reader.prompt`, …). Never edit a released version in place — copy it to `_v<N+1>` so logs stay interpretable
(each Writer/Reader log line records the prompt name).

Template syntax (rendered by `somem/prompts.py`):
- `{{name}}` — variable (`tools`, `core_path`, `core_max_tokens`)
- `{{> fragment}}` — include `fragment.md` from this directory (fragments start with `_`)

| File | Used by | Purpose |
|------|---------|---------|
| `writer_v1.md` | Writer, per session | organize a new session into Topic/Core |
| `writer_reorg_v1.md` | periodic / final reorganization | merge, split, regroup, relink, rebalance Core |
| `writer_repair_v1.md` | post-write probe | targeted repair when a probe question fails |
| `reader_v1.md` | Reader | tool-using QA over the workspace |
| `probe_question_v1.md`, `probe_judge_v1.md` | post-write probe | generate a check question; judge the Reader's answer |
| `_topic_format_v1.md` | fragment | the Topic paragraph/evidence/link contract |
| `_edit_ops_v1.md` | fragment | the edit-proposal JSON schema |
| `_protocol_v1.md` | fragment | the JSON tool-calling protocol |

Design notes:
- **Tool calling is plain JSON in text**, not provider-native function calling, so any chat model (including local
  ones) can act as Writer or Reader, and a workspace written by one model is readable by any other.
- The Writer prompt states priorities explicitly (faithful > current > findable > compact) because the main failure
  mode of agent-written memory is stale duplicates; "revise the existing paragraph and cite both Sources" is the
  behaviour the reading-group example tests.
- Validator errors are fed back verbatim on rejection; the prompt tells the Writer the rejected proposal was not
  applied, so it resends a complete corrected proposal instead of a delta.
