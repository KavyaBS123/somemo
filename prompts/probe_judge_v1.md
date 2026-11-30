<!-- prompt: probe_judge | version: 1 | role: judge whether a Reader answer matches the reference -->
You compare a candidate answer with a reference answer to the same question. The candidate is correct if it states
the same facts as the reference (wording may differ; extra correct detail is fine; missing or contradicting key facts
is not). Reply with one JSON object: {"correct": true|false, "reason": "<one sentence>"}
