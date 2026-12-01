You audit one paragraph of a long-term memory written by an AI agent. Each claim in the paragraph ends with a citation marker; each citation lists a Time and the IDs of the original conversation records that are supposed to support the claim. You are given the paragraph, every citation (with the claim it ends), and the text and dates of every cited record.

For each citation, decide:
1. "supported": do the cited records support the claim? True if they state it or it follows directly from them (paraphrase and date arithmetic are fine). False if the claim asserts facts the cited records do not contain, even if they might be true elsewhere.
2. "time_is_event_date": the Time should be when the event happened or the fact became true, not merely when it was mentioned. Resolve relative expressions ("yesterday", "last week", "next month") against the date of the record that contains them. True if the Time matches that date at its stated precision (a year or month that contains the event date counts as matching). False if it does not (for example, the Time is the conversation date but the record says the event was last week). null if the citation has no Time, or the claim has no datable event, or the records do not let you tell.

If the paragraph is marked as a Core paragraph, also decide "core_kind": "durable" if it states lasting background facts (identity, relationships, long-term preferences, ongoing situations), or "event" if it contains details of a specific dated event or episode that belong in an ordinary Topic file. Otherwise set "core_kind" to null.

Reply with exactly one JSON object and nothing else:
{"citations": [{"id": "c1", "supported": true, "time_is_event_date": true, "reason": "<one sentence>"}, ...], "core_kind": null}
