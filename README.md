# compaction-carryover

Compact a long transcript without losing the ids, file paths and open obligations the next turn depends on, and without ever summarizing something that was already a summary.

```ts
import { compact } from 'compaction-carryover';

const result = await compact(transcript, {
  budget: 200_000,
  countTokens: providerTokenizer,   // required, there is no default
  triggerRatio: 0.85,               // compaction runs above this
  targetRatio: 0.6,                 // and always lands at or below this
  keepRecentTurns: 2,
  summarize: async ({ messages, maxTokens, carryover }) => {
    // messages are raw messages only, never a digest
    return await callModel(messages, maxTokens);
  },
});

if (result.action === 'compact') {
  console.log(`${result.tokensBefore} to ${result.tokensAfter}, generation ${result.generation}`);
} else {
  console.log(result.reason, result.detail);   // the transcript is returned untouched
}
```

`transcript` is an array of messages, each with a strictly increasing `seq`. Compaction replaces a span of it with a single `Digest`, which you pass straight back on the next call.

## One threshold is a loop

The obvious design is a single high water mark: when the transcript passes 85 percent of the budget, summarize the oldest part until it drops back under 85 percent. That is stable only if the thing that pushed you over was smaller than the thing you freed, and in an agent loop it usually is not.

A compaction that frees 8 percent of the budget puts you at 84 percent. One tool result at 2 percent of the budget puts you at 86 percent, and compaction runs again. Now the loop is: every turn, one model call to summarize, and the oldest surviving material gets summarized a second time, then a third. Over 24 turns of a 60 token turn against a 600 token budget, that design in `test/compact.test.ts` fires the summarizer 17 times. This module fires it 3 times on the same input.

The fix is two thresholds instead of one. `triggerRatio` decides when compaction runs. `targetRatio` decides where it stops. They are separate numbers, and the gap between them is the band that a single tool result has to climb before anything happens again. A band narrower than 0.05 is rejected at the call, with a message saying why, because a narrow band is the same bug wearing a config file.

Below the trigger, `compact()` returns the array you handed it. Not a copy, the same reference, so `result.messages === transcript` is true and an equality check upstream does not see a change that did not happen.

## The minimum reduction is arithmetic, not a hope

"Free at least N tokens or abort" is usually written as a check. Here it falls out of the sizing and can be shown:

```
tokensBefore = fixed + span            (fixed is the pinned messages, the kept turns and requestOverhead)
tokensBefore > trigger                 (compaction only runs above the trigger)
tokensAfter  = fixed + digest <= target
reduction    = tokensBefore - tokensAfter >= trigger - target
```

So every compaction that runs frees at least the whole hysteresis band. The planner still computes `guaranteedReduction` and throws `CompactionInvariantError` if it comes out below the band, because that would mean the sizing is wrong rather than the caller, and it is much better found in a test than in production.

The one quantity that cannot be measured before the fact is the prose, because it does not exist yet. The summarizer is given an explicit `maxTokens`, and the finished digest is measured against the target before it is applied. A summarizer that overruns its allowance gets its output discarded and the transcript comes back untouched with `reason: 'summarizer-overran'`. Compaction never returns a transcript above the target.

## A summary of a summary

The second half of the thrash is quieter. If the summarizer is handed whatever happens to be in the transcript, then on the second round it is handed the first summary, and the second summary is a paraphrase of a paraphrase. Four rounds in, the order id in the digest is one the model reconstructed, not one anybody wrote down.

Every digest carries a `generation`. Generation 1 was written from raw messages. Generation 2 and above are produced by **merging** digests, and a merge never calls a model:

- **Carryover** (ids, paths, obligations) is merged as a set union. The tenth merge holds the same values as the first, byte for byte, because a union of extracted strings has no opportunity to drift.
- **Notes** (the prose) are copied verbatim. Each note records the seq range it was written from, and the ranges tile the digest span without overlapping.
- When a digest has more than `maxNotes` notes, the oldest note is dropped **whole** and counted in `droppedNotes`.

Dropping a note loses information. Rewriting the surviving notes into a shorter one loses information too, and hides it, and does it again every round. Only one of those two is honest, so prose decays by deletion and never by paraphrase.

The guarantee is structural, not a comment. `SummaryRequest.messages` is typed `readonly RawMessage[]`, the array is built by filtering on `kind === 'message'`, and `compact()` re-checks it at runtime before the call. The test suite runs 24 rounds with a summarizer that tags its own output and asserts that tag never appears in any later summarizer input.

## Carryover is extracted, not requested

"Be sure to preserve all file paths and identifiers" in a system prompt is not a mechanism. It works most of the time, which is worse than failing, because the times it does not work look exactly like the times it does.

`extract.ts` pulls three things out of raw message text with patterns, before any model is involved:

- **Ids**: uuids, hex hashes, prefixed ids such as `ord_88f21` and `PR-1420`, labelled ids such as `orderId: ab12cd`, and issue references such as `#1420`.
- **Paths**: absolute POSIX paths, Windows paths, relative paths carrying an extension, and URLs.
- **Obligations**: an assistant tool call with no matching result, an unchecked `- [ ]` box, and `TODO:` / `FIXME:` / `ACTION:` / `NEXT:` markers.

Three decisions in there are not the obvious ones.

**Ids and paths are collected in separate passes, but each pass blocks its own overlaps.** Run every pattern independently and a uuid also reports two fragments of itself, because `e29b-41d4` satisfies the prefixed id pattern and there is a word boundary at every hyphen. Block across passes instead and you lose the run id in `/var/log/run-12ab/out.log`, which is exactly the identifier somebody wanted carried. So overlaps are resolved within ids and within paths, and never between them.

**There is no "I will" detector.** Reading commitments out of assistant prose is guessing dressed as extraction, and it is the failure mode this module exists to avoid. An obligation is only recognised where the transcript states one structurally.

**Discharges are scanned over the whole transcript, openings only over the span being compacted.** A `- [x]` sitting verbatim below the digest closes an obligation opened above it. Scan only the compacted span and the digest reports an obligation as open that the model can see was finished, which is a false alarm it cannot resolve. `DONE: rotate the key`, `- [x] rotate the key` and `TODO: Rotate the key.` all normalize to the same key, so any of them closes any other.

Credential shaped tokens are dropped from the id set. A digest gets copied into every later prompt and into whatever log it lands in, and an extractor that treats `ghp_...` as an interesting identifier turns one leak into a permanent one.

## When it will not compact

Four situations return `action: 'abort'` with the transcript unchanged rather than a best effort:

| reason | what happened |
| --- | --- |
| `nothing-to-compact` | everything older than `keepRecentTurns` is already one digest or pinned |
| `floor-exceeds-target` | the pinned messages and kept turns exceed the target on their own |
| `target-unreachable` | the digest header and carryover leave less than `minSummaryTokens` under the target |
| `carryover-overflow` | more than `maxCarryoverPerKind` ids, paths or obligations to carry |

`carryover-overflow` is the one worth arguing about. The alternative is dropping the oldest ids to make the digest fit, which would let this module return a digest that quietly does not carry everything forward, and carrying them is the only thing it is for. So it refuses and says to raise the cap, raise the budget, or start a fresh session.

## Known limitations

**Carryover only grows.** Ids and paths are never evicted, and only discharged obligations leave the set. A long enough session eventually hits `maxCarryoverPerKind` and aborts. That is deliberate, but it does mean this is not a module you can point at an unbounded session and forget.

**Token accounting is per message plus a fixed request overhead**, not a count of the assembled request. Tokenizers are not perfectly additive across message boundaries, so the total can be off by a small amount. Pass the difference as `requestOverhead` if you need it exact.

**The extractors are pattern based and both miss and over match.** Ids with no digits and no recognisable prefix are not found. `ES-2022` looks enough like an id to be collected. Paths with spaces in them are truncated at the first space. Markers and checkboxes must start a line, so a `TODO:` in the middle of a sentence is not seen. Everything here is tuned for precision on agent transcripts, not for recall on arbitrary English.

**Discharge matching is textual.** Two different tasks that normalize to the same string discharge each other, and a task closed by a paraphrase rather than by a checkbox or a `DONE:` line stays open.

**A merged digest reports one span.** After several merges `coversFrom..coversTo` is the union of everything compacted so far, and the per note ranges are the only record of which prose came from where.

**No adversarial review has been run against this repo yet.** The test suite is written to attack the design, but nobody has tried to break it from the outside.

## Test

```bash
npm install
npm test   # 119 tests: hysteresis, thrash over 24 rounds, generation counting, extraction, refusals
```

`npx vitest run --no-file-parallelism` if you want the runs serialized.

## License

MIT
