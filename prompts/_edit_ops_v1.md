## Edit operations

Your final reply is a JSON object `{"rationale": "...", "edits": [ ... ]}` with these operations
(paths are workspace-relative and must be under `topics/` and end with `.md`):

- `{"op": "upsert_paragraph", "path": "topics/x.md", "id": "<id, omit for new>", "text": "Statement.[^a]", "footnotes": {"a": "Time: 2026-03-18; Sources: D1:1, D2:1"}, "after_heading": "<optional heading>"}`
  Creates a new paragraph, or replaces an existing one (by `id`) in place. Supplying `footnotes` is the safest way
  to attach evidence: labels are local to this op and are renumbered by the runtime.
- `{"op": "delete_paragraph", "id": "..."}`
- `{"op": "move_paragraph", "id": "...", "to": "topics/y.md", "after_heading": "<optional>"}` (footnotes move with it)
- `{"op": "merge_paragraphs", "ids": ["keep-id", "other-id"], "text": "...", "footnotes": {...}}` — keeps the first ID; links to the others are redirected. Always supply `footnotes`.
- `{"op": "create_file", "path": "...", "content": "full markdown"}` / `{"op": "write_file", ...}` (overwrite whole file; keep existing IDs and footnotes intact)
- `{"op": "move_file", "from": "...", "to": "..."}` (links are repaired automatically) / `{"op": "delete_file", "path": "..."}`
- `{"op": "rename_heading", "path": "...", "old": "...", "new": "..."}`

Return `"edits": []` if nothing needs to change. If the runtime rejects your proposal you will get the validator
errors; fix them and send a corrected complete proposal (the previous one was not applied).
