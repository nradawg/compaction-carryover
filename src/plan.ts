import { capNotes, currentGeneration, notePrefix, renderDigest } from './digest.js';
import { extractCarryover, mergeCarryover, scanDischarges } from './extract.js';
import {
  CompactionConfigError,
  CompactionInvariantError,
  type Carryover,
  type Digest,
  type DigestNote,
  type Message,
  type RawMessage,
} from './types.js';

export type PlanReason =
  | 'below-trigger'
  | 'ready'
  | 'nothing-to-compact'
  | 'floor-exceeds-target'
  | 'target-unreachable'
  | 'carryover-overflow';

export interface ResolvedOptions {
  readonly budget: number;
  readonly countTokens: (text: string) => number;
  readonly triggerRatio: number;
  readonly targetRatio: number;
  readonly keepRecentTurns: number;
  readonly maxNotes: number;
  readonly maxCarryoverPerKind: number;
  readonly minSummaryTokens: number;
  readonly requestOverhead: number;
}

/** Everything the applier needs, already sized. Producing it never calls the summarizer. */
export interface CompactionWork {
  readonly pinnedBefore: readonly RawMessage[];
  readonly pinnedAfter: readonly RawMessage[];
  readonly tail: readonly Message[];
  /** The only messages a summarizer is ever handed. Generation zero by construction. */
  readonly rawSpan: readonly RawMessage[];
  readonly carryover: Carryover;
  readonly notes: readonly DigestNote[];
  readonly droppedNotes: number;
  readonly coversFrom: number;
  readonly coversTo: number;
  /** Span of the raw messages actually being summarized, which is narrower than the digest span. */
  readonly noteFrom: number;
  readonly noteTo: number;
  readonly generation: number;
  readonly fixedTokens: number;
  readonly shellTokens: number;
  readonly notePrefixTokens: number;
  readonly summaryBudgetTokens: number;
  readonly replacedTokens: number;
  readonly projectedTokens: number;
  /** Tokens this compaction is guaranteed to free. Never less than the hysteresis band. */
  readonly guaranteedReduction: number;
}

export interface CompactionPlan {
  readonly action: 'none' | 'compact' | 'abort';
  readonly reason: PlanReason;
  readonly detail: string;
  readonly tokensBefore: number;
  readonly triggerTokens: number;
  readonly targetTokens: number;
  readonly generation: number;
  readonly work: CompactionWork | null;
}

export function measure(text: string, countTokens: (t: string) => number): number {
  const n = countTokens(text);
  // A NaN count makes every budget comparison false, so compaction quietly stops happening and
  // the transcript grows past the budget until the provider rejects it. Fail here instead.
  if (typeof n !== 'number' || !Number.isFinite(n) || n < 0) {
    throw new CompactionConfigError(
      `The countTokens callback returned ${String(n)} for a ${text.length} character string. ` +
        'Every decision in this module is a comparison against a token count, so a value that is ' +
        'not a finite number at or above zero silently disables compaction instead of failing. ' +
        'Fix the tokenizer so it always returns a finite count.',
    );
  }
  return n;
}

export function sizeOf(m: Message, countTokens: (t: string) => number): number {
  return m.kind === 'digest' ? measure(renderDigest(m), countTokens) : measure(m.text, countTokens);
}

export function totalTokens(messages: readonly Message[], o: ResolvedOptions): number {
  let sum = o.requestOverhead;
  for (const m of messages) sum += sizeOf(m, o.countTokens);
  return sum;
}

/**
 * A turn starts at a user message and runs until the next one. Compacting at any other boundary
 * splits a tool call from its result or an answer from its question, and the digest then has to
 * describe half an exchange. A pinned message does not open a turn.
 */
function turnStartIndexes(messages: readonly Message[]): number[] {
  const starts: number[] = [];
  messages.forEach((m, i) => {
    if (m.kind === 'message' && m.role === 'user' && m.pinned !== true) starts.push(i);
  });
  return starts;
}

function boundaryFor(messages: readonly Message[], keepRecentTurns: number): number {
  if (keepRecentTurns === 0) return messages.length;
  const starts = turnStartIndexes(messages);
  if (starts.length <= keepRecentTurns) return 0;
  return starts[starts.length - keepRecentTurns] ?? 0;
}

export function buildPlan(messages: readonly Message[], o: ResolvedOptions): CompactionPlan {
  const triggerTokens = Math.floor(o.budget * o.triggerRatio);
  const targetTokens = Math.floor(o.budget * o.targetRatio);
  const tokensBefore = totalTokens(messages, o);
  const generation = currentGeneration(messages);
  const base = { tokensBefore, triggerTokens, targetTokens, generation, work: null };

  // The whole point of the hysteresis band: below the trigger nothing happens, even if the
  // transcript is above the target. Acting on the target instead would fire on every turn.
  if (tokensBefore <= triggerTokens) {
    return {
      ...base,
      action: 'none',
      reason: 'below-trigger',
      detail:
        `The transcript is ${tokensBefore} tokens and the trigger is ${triggerTokens}, so nothing was compacted. ` +
        `Compaction only runs above the trigger and always compacts down to ${targetTokens}, which is what keeps ` +
        'one tool call from starting another round.',
    };
  }

  const boundary = boundaryFor(messages, o.keepRecentTurns);
  const span = messages.slice(0, boundary);
  const tail = messages.slice(boundary);
  const pinned = span.filter((m): m is RawMessage => m.kind === 'message' && m.pinned === true);
  const rawSpan = span.filter((m): m is RawMessage => m.kind === 'message' && m.pinned !== true);
  const priorDigests = span.filter((m): m is Digest => m.kind === 'digest');

  const replaced: Message[] = [...priorDigests, ...rawSpan];
  const canMergeOnly = rawSpan.length === 0 && priorDigests.length > 1;
  if (rawSpan.length === 0 && !canMergeOnly) {
    return {
      ...base,
      action: 'abort',
      reason: 'nothing-to-compact',
      detail:
        `The transcript is ${tokensBefore} tokens, above the trigger of ${triggerTokens}, but everything older ` +
        `than the last ${o.keepRecentTurns} turn(s) is already a single digest or pinned. Compacting again would ` +
        'rewrite work that has already been compacted. Lower keepRecentTurns, raise the budget, or end the session.',
    };
  }

  const coversFrom = Math.min(...replaced.map((m) => (m.kind === 'digest' ? m.coversFrom : m.seq)));
  const coversTo = Math.max(...replaced.map((m) => m.seq));
  const generationOut = priorDigests.length > 0 ? currentGeneration(priorDigests) + 1 : 1;

  const allRaw = messages.filter((m): m is RawMessage => m.kind === 'message');
  const discharged = scanDischarges(allRaw);
  const fresh = extractCarryover(rawSpan, discharged);
  const carryover = mergeCarryover([...priorDigests.map((d) => d.carryover), fresh], discharged);

  if (
    carryover.ids.length > o.maxCarryoverPerKind ||
    carryover.paths.length > o.maxCarryoverPerKind ||
    carryover.obligations.length > o.maxCarryoverPerKind
  ) {
    return {
      ...base,
      action: 'abort',
      reason: 'carryover-overflow',
      detail:
        `Compacting would carry ${carryover.ids.length} ids, ${carryover.paths.length} paths and ` +
        `${carryover.obligations.length} open obligations, and the limit is ${o.maxCarryoverPerKind} of each. ` +
        'This module will not drop identifiers to make a digest fit, because carrying them is the guarantee it ' +
        'exists to provide. Raise maxCarryoverPerKind, raise the budget, or start a fresh session.',
    };
  }

  const fixedTokens =
    o.requestOverhead +
    pinned.reduce((a, m) => a + sizeOf(m, o.countTokens), 0) +
    tail.reduce((a, m) => a + sizeOf(m, o.countTokens), 0);

  if (fixedTokens > targetTokens) {
    return {
      ...base,
      action: 'abort',
      reason: 'floor-exceeds-target',
      detail:
        `The pinned messages and the last ${o.keepRecentTurns} turn(s) are ${fixedTokens} tokens on their own, ` +
        `above the target of ${targetTokens}. No digest can bring the transcript to target because none of that ` +
        'material is compactable. Lower keepRecentTurns, unpin something, or raise the budget.',
    };
  }

  const priorNotes = priorDigests.flatMap((d) => [...d.notes]);
  const priorDropped = priorDigests.reduce((a, d) => a + d.droppedNotes, 0);
  const reserve = rawSpan.length > 0 ? 1 : 0;
  const capped = capNotes(priorNotes, Math.max(0, o.maxNotes - reserve));
  let notes = capped.kept;
  let dropped = priorDropped + capped.dropped;

  const shellFor = (ns: readonly DigestNote[], d: number): Digest => ({
    kind: 'digest',
    seq: coversTo,
    coversFrom,
    coversTo,
    generation: generationOut,
    notes: ns,
    droppedNotes: d,
    carryover,
  });

  // A note records the messages it was written from, not the span of the digest holding it.
  // Widening it to the digest span would claim the note summarizes material that was summarized
  // one or more merges ago, and the provenance of every earlier note would read as a duplicate.
  const noteFrom = rawSpan.length > 0 ? Math.min(...rawSpan.map((m) => m.seq)) : coversFrom;
  const noteTo = rawSpan.length > 0 ? Math.max(...rawSpan.map((m) => m.seq)) : coversTo;

  const prefixTokens = reserve === 1 ? measure(notePrefix(noteFrom, noteTo), o.countTokens) : 0;
  let shellTokens = measure(renderDigest(shellFor(notes, dropped)), o.countTokens);
  const need = (): number => fixedTokens + shellTokens + prefixTokens + (reserve === 1 ? o.minSummaryTokens : 0);
  while (need() > targetTokens && notes.length > 0) {
    notes = notes.slice(1);
    dropped += 1;
    shellTokens = measure(renderDigest(shellFor(notes, dropped)), o.countTokens);
  }

  if (need() > targetTokens) {
    return {
      ...base,
      action: 'abort',
      reason: 'target-unreachable',
      detail:
        `Even with every earlier note dropped, the digest header and its ${carryover.ids.length} ids, ` +
        `${carryover.paths.length} paths and ${carryover.obligations.length} obligations cost ${shellTokens} tokens, ` +
        `which leaves less than the ${o.minSummaryTokens} tokens a summary needs under the target of ${targetTokens}. ` +
        'Raise the budget or the target ratio, or lower keepRecentTurns so less verbatim material competes with it.',
    };
  }

  const summaryBudgetTokens = reserve === 1 ? targetTokens - fixedTokens - shellTokens - prefixTokens : 0;
  const replacedTokens = replaced.reduce((a, m) => a + sizeOf(m, o.countTokens), 0);
  const digestUpperBound = shellTokens + prefixTokens + summaryBudgetTokens;
  const projectedTokens = fixedTokens + digestUpperBound;
  const guaranteedReduction = tokensBefore - projectedTokens;

  // The minimum reduction is not a policy knob, it falls out of the arithmetic. The total is
  // fixedTokens plus the span, compaction only runs above the trigger, and the result is at most
  // the target, so the reduction is at least trigger minus target: the whole hysteresis band.
  // A compaction that freed less than that would be the thrash this module exists to prevent, so
  // reaching this branch means the sizing above is wrong rather than the caller.
  if (guaranteedReduction < triggerTokens - targetTokens) {
    throw new CompactionInvariantError(
      `The plan would free ${guaranteedReduction} tokens, less than the hysteresis band of ` +
        `${triggerTokens - targetTokens}. Compaction only runs above the trigger and always lands at or below ` +
        'the target, so this is arithmetically impossible and means the sizing is wrong. This is a bug in ' +
        'compaction-carryover.',
    );
  }

  return {
    ...base,
    action: 'compact',
    reason: 'ready',
    detail:
      `Compacting seq ${coversFrom} to ${coversTo} into a generation ${generationOut} digest, taking the transcript ` +
      `from ${tokensBefore} tokens to at most ${projectedTokens}, at or below the target of ${targetTokens}, ` +
      `which frees at least ${guaranteedReduction} tokens.`,
    work: {
      pinnedBefore: pinned.filter((m) => m.seq < coversTo),
      pinnedAfter: pinned.filter((m) => m.seq > coversTo),
      tail,
      rawSpan,
      carryover,
      notes,
      droppedNotes: dropped,
      coversFrom,
      coversTo,
      noteFrom,
      noteTo,
      generation: generationOut,
      fixedTokens,
      shellTokens,
      notePrefixTokens: prefixTokens,
      summaryBudgetTokens,
      replacedTokens,
      projectedTokens,
      guaranteedReduction,
    },
  };
}
