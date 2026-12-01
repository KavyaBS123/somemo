#!/usr/bin/env bash
# Offline demo of the paper's reading-group example.
# Writer/Reader replies are replayed from examples/reading_group/*_replay.json (no API key needed);
# everything else (Source archive, validation, install, views, tools) is the real runtime.
# Paragraph IDs are deterministic (seed = 0), so the replay can refer to ^0caf5cdf.
set -euo pipefail
cd "$(dirname "$0")/.."
WS="${1:-$(mktemp -d)/memory}"
mkdir -p "$WS"
cp examples/reading_group/somem.toml examples/reading_group/*_replay.json "$WS"/
opensomem -w "$WS" ingest examples/reading_group/session1.json examples/reading_group/session2.json
echo; echo "--- workspace";               opensomem -w "$WS" inspect
echo; echo "--- topics/events.md";        opensomem -w "$WS" inspect topics/events.md
echo; echo "--- timeline/2026/03/18.md";  opensomem -w "$WS" inspect timeline/2026/03/18.md
echo; echo "--- paragraph ^0caf5cdf";     opensomem -w "$WS" inspect --graph 0caf5cdf
echo; echo "--- validate";                opensomem -w "$WS" validate
echo; echo "--- ask";  opensomem -w "$WS" ask "When and where is the meeting, and why did it move?" --date 2026-03-15 --trace
echo; echo "workspace: $WS   (logs in $WS/.somem/logs/)"
