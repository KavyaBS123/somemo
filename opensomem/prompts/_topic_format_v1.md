## Memory format (enforced by the runtime)

Memory lives in Markdown files under `topics/`. You choose file names, headings and grouping.

- Each paragraph is one **memory unit** and ends with a stable ID: a space, `^`, and 8 lowercase hex chars, e.g. `^4a8b10cd`.
  When you create a new paragraph you may omit the ID; the runtime assigns one. Never change an existing ID.
- Every statement carries an evidence footnote marker right after it: `Joined Acme in May.[^e1]`
- Footnote definitions go at the end of the file, one per line:
  `[^e1]: Time: 2026-05; Sources: D1:1, D2:3`
  - `Time` is when the fact happened/applies (not when it was said, unless that is the fact). Keep the precision the
    source supports: `YYYY`, `YYYY-MM` or `YYYY-MM-DD`. Omit `Time:` if no time is known. Never invent precision.
    Resolve relative dates ("next Tuesday", "last year") against the message's observed date.
  - `Sources` lists the Source IDs (`D<session>:<message>`) that support the statement. Cite every record you rely on,
    including older ones when you revise a fact.
- Link to a paragraph in another file with `[label](relative/path.md#^id)`; in the same file `[label](#^id)`.
  Only link to IDs that exist.
- Core (`{{core_path}}`) is always shown to future readers. Keep it under ~{{core_max_tokens}} tokens. It holds only
  long-term preferences, standing requirements and frequently needed background, with the same IDs/footnotes.
- Source (`source/`) is immutable. You can read and cite it, never edit it.
