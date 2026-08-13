import { renderDigest } from './digest.js';
import { buildPlan, measure, sizeOf, totalTokens, type CompactionPlan, type ResolvedOptions } from './plan.js';
import {
  CompactionConfigError,
  CompactionInputError,
  CompactionInvariantError,
  type Digest,
  type Message,
  type SummaryRequest,
} from './types.js';

export * from './types.js';
export { renderDigest, capNotes, currentGeneration } from './digest.js';
export { extractRefs, extractCarryover, mergeCarryover, scanOpenings, scanDischarges } from './extract.js';
export type { CompactionPlan, CompactionWork, PlanReason, ResolvedOptions } from './plan.js';

/**
 * The gap between trigger and target has to be wide enough that a single tool result cannot
 * refill it. A band of a few percent is the thrash this module was written to stop.
 */
const MIN_HYSTERESIS = 0.05;

const DEFAULTS = {
  triggerRatio: 0.85,
  targetRatio: 0.6,
  keepRecentTurns: 2,
  maxNotes: 8,
  maxCarryoverPerKind: 512,
  minSummaryTokens: 64,
  requestOverhead: 0,
} as const;

export interface CompactOptions {
  /** Total token budget for the request, including whatever the model is allowed to write back. */
  readonly budget: number;
  /** Provider tokenizer. There is no default, because a wrong count turns a budget into a guess. */
  readonly countTokens: (text: string) => number;
  /** Called at most once per compaction, and only ever with raw messages. */
  readonly summarize: (request: SummaryRequest) => string | Promise<string>;
  /** Fraction of the budget above which compaction runs. Default 0.85. */
  readonly triggerRatio?: number;
  /** Fraction of the budget compaction must reach. Default 0.6. Must be at least 0.05 below the trigger. */
  readonly targetRatio?: number;
  /** Turns kept verbatim at the end of the transcript. Default 2. */
  readonly keepRecentTurns?: number;
  /** Maximum prose notes a digest may hold. Default 8. Oldest are dropped whole, never rewritten. */
  readonly maxNotes?: number;
  /** Refuse to compact rather than drop identifiers past this count. Default 512. */
  readonly maxCarryoverPerKind?: number;
  /** A summary shorter than this is not worth the round trip. Default 64. */
  readonly minSummaryTokens?: number;
  /** Tokens charged to the request that no message owns: schemas, envelope framing. Default 0. */
  readonly requestOverhead?: number;
}

export type CompactionAction = 'none' | 'compact' | 'abort';

export interface CompactionResult {
  /** On any action other than compact this is the input array itself, not a copy. */
  readonly messages: readonly Message[];
  readonly action: CompactionAction;
  readonly reason: string;
  readonly detail: string;
  readonly tokensBefore: number;
  readonly tokensAfter: number;
  readonly triggerTokens: number;
  readonly targetTokens: number;
  readonly generation: number;
  readonly summarizerCalls: number;
  readonly digest: Digest | null;
}

function requireRatio(name: string, value: number): void {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0 || value > 1) {
    throw new CompactionConfigError(
      `${name} was ${String(value)} and it must be a finite number greater than 0 and at most 1. ` +
        'It is read as a fraction of the budget, so a value outside that range produces a threshold ' +
        'that is either never reached or reached immediately. Pass a fraction such as 0.85.',
    );
  }
}

export function resolveOptions(options: CompactOptions): ResolvedOptions {
  if (typeof options.countTokens !== 'function') {
    throw new CompactionConfigError(
      'countTokens is required and must be a function. There is no built in estimate because a ' +
        'character based guess is wrong by a factor of three on non English text, and every decision ' +
        'here compares a count against the budget. Pass your provider tokenizer.',
    );
  }
  if (typeof options.summarize !== 'function') {
    throw new CompactionConfigError(
      'summarize is required and must be a function. It receives the raw messages being compacted ' +
        'and a token allowance, and it must return prose within that allowance.',
    );
  }
  if (!Number.isFinite(options.budget) || options.budget <= 0) {
    throw new CompactionConfigError(
      `budget was ${String(options.budget)} and it must be a finite number of tokens above zero. ` +
        'Trigger and target are fractions of it, so a non positive budget makes both thresholds zero ' +
        'and compaction fires on an empty transcript.',
    );
  }

  const triggerRatio = options.triggerRatio ?? DEFAULTS.triggerRatio;
  const targetRatio = options.targetRatio ?? DEFAULTS.targetRatio;
  requireRatio('triggerRatio', triggerRatio);
  requireRatio('targetRatio', targetRatio);
  if (triggerRatio - targetRatio < MIN_HYSTERESIS) {
    throw new CompactionConfigError(
      `triggerRatio ${triggerRatio} and targetRatio ${targetRatio} leave a band of ` +
        `${(triggerRatio - targetRatio).toFixed(3)}, and the minimum is ${MIN_HYSTERESIS}. ` +
        'A narrow band means one tool result refills the space that compaction just freed, so the ' +
        'session re-summarizes on almost every turn. Move the target further below the trigger.',
    );
  }

  const keepRecentTurns = options.keepRecentTurns ?? DEFAULTS.keepRecentTurns;
  if (!Number.isInteger(keepRecentTurns) || keepRecentTurns < 0) {
    throw new CompactionConfigError(
      `keepRecentTurns was ${String(keepRecentTurns)} and it must be an integer of zero or more. ` +
        'It decides how much of the recent conversation stays verbatim, and a fractional or negative ' +
        'value has no boundary to cut at.',
    );
  }
  const maxNotes = options.maxNotes ?? DEFAULTS.maxNotes;
  if (!Number.isInteger(maxNotes) || maxNotes < 0) {
    throw new CompactionConfigError(
      `maxNotes was ${String(maxNotes)} and it must be an integer of zero or more. It bounds how many ` +
        'prose notes a digest carries, and notes are dropped whole rather than rewritten.',
    );
  }
  const maxCarryoverPerKind = options.maxCarryoverPerKind ?? DEFAULTS.maxCarryoverPerKind;
  if (!Number.isInteger(maxCarryoverPerKind) || maxCarryoverPerKind < 1) {
    throw new CompactionConfigError(
      `maxCarryoverPerKind was ${String(maxCarryoverPerKind)} and it must be an integer of one or more. ` +
        'It is the point at which this module refuses to compact rather than silently drop identifiers.',
    );
  }
  const minSummaryTokens = options.minSummaryTokens ?? DEFAULTS.minSummaryTokens;
  if (!Number.isInteger(minSummaryTokens) || minSummaryTokens < 1) {
    throw new CompactionConfigError(
      `minSummaryTokens was ${String(minSummaryTokens)} and it must be an integer of one or more. ` +
        'A summary with no room to say anything costs a model call and returns nothing usable.',
    );
  }
  const requestOverhead = options.requestOverhead ?? DEFAULTS.requestOverhead;
  if (!Number.isFinite(requestOverhead) || requestOverhead < 0) {
    throw new CompactionConfigError(
      `requestOverhead was ${String(requestOverhead)} and it must be a finite number of zero or more. ` +
        'It is charged against the budget on every call and never attached to a message.',
    );
  }

  return {
    budget: options.budget,
    countTokens: options.countTokens,
    triggerRatio,
    targetRatio,
    keepRecentTurns,
    maxNotes,
    maxCarryoverPerKind,
    minSummaryTokens,
    requestOverhead,
  };
}

const ROLES = new Set(['system', 'user', 'assistant', 'tool']);

export function validateTranscript(messages: readonly Message[]): void {
  if (!Array.isArray(messages)) {
    throw new CompactionInputError('The transcript must be an array of messages and digests.');
  }
  let previous = Number.NEGATIVE_INFINITY;
  for (const m of messages) {
    if (m === null || typeof m !== 'object') {
      throw new CompactionInputError(
        'The transcript contained an entry that is not an object. Every entry must be a message with ' +
          "kind 'message' or a digest with kind 'digest'.",
      );
    }
    if (!Number.isInteger(m.seq)) {
      throw new CompactionInputError(
        `An entry had seq ${String(m.seq)}, which is not an integer. Digests record the span they cover ` +
          'as a seq range, so a non integer position makes it impossible to say what a digest replaced.',
      );
    }
    if (m.seq <= previous) {
      throw new CompactionInputError(
        `seq ${m.seq} appeared after seq ${previous}, so the transcript is not strictly increasing. ` +
          'Carryover and the compaction watermark are both keyed on seq, and a repeated or out of order ' +
          'value would let the same span be compacted twice. Renumber the transcript before calling.',
      );
    }
    previous = m.seq;

    if (m.kind === 'message') {
      if (!ROLES.has(m.role)) {
        throw new CompactionInputError(
          `The message at seq ${m.seq} had role ${JSON.stringify(m.role)}, which is not one of system, ` +
            'user, assistant or tool. Turn boundaries are decided by role, so an unknown role would be ' +
            'compacted at an arbitrary point in the conversation.',
        );
      }
      if (typeof m.text !== 'string') {
        throw new CompactionInputError(
          `The message at seq ${m.seq} had a text field of type ${typeof m.text} rather than a string. ` +
            'Ids, paths and obligations are extracted from that text, so a non string means the carryover ' +
            'for that message would silently be empty.',
        );
      }
      if (m.toolCallId !== undefined && (typeof m.toolCallId !== 'string' || m.toolCallId === '')) {
        throw new CompactionInputError(
          `The message at seq ${m.seq} had a toolCallId of ${JSON.stringify(m.toolCallId)}. When present it ` +
            'must be a non empty string, because empty ids match each other and would let one tool result ' +
            'discharge every outstanding call.',
        );
      }
      if (m.role === 'tool' && m.toolCallId === undefined) {
        throw new CompactionInputError(
          `The tool message at seq ${m.seq} has no toolCallId. Without it this module cannot tell which ` +
            'call the result answers, so the call stays listed as an open obligation forever and every ' +
            'later digest repeats it. Attach the id the provider returned.',
        );
      }
    } else if (m.kind === 'digest') {
      if (!Number.isInteger(m.generation) || m.generation < 1) {
        throw new CompactionInputError(
          `The digest at seq ${m.seq} had generation ${String(m.generation)}. A digest is generation 1 or ` +
            'above by definition, and generation 0 would mark summarized prose as raw material and let it ' +
            'be summarized again.',
        );
      }
      if (!Number.isInteger(m.coversFrom) || !Number.isInteger(m.coversTo) || m.coversFrom > m.coversTo) {
        throw new CompactionInputError(
          `The digest at seq ${m.seq} covers ${String(m.coversFrom)}..${String(m.coversTo)}, which is not a ` +
            'valid span. A digest must record the exact seq range it replaced so a later merge knows what ' +
            'is already accounted for.',
        );
      }
      if (m.seq !== m.coversTo) {
        throw new CompactionInputError(
          `The digest at seq ${m.seq} claims to cover up to ${m.coversTo}. A digest must sit at the end of ` +
            'the span it replaced, otherwise it sorts into the middle of messages it already summarized.',
        );
      }
      if (!Array.isArray(m.notes) || m.carryover === null || typeof m.carryover !== 'object') {
        throw new CompactionInputError(
          `The digest at seq ${m.seq} is missing its notes array or its carryover set. Both are produced by ` +
            'this module and must be passed back unchanged.',
        );
      }
    } else {
      throw new CompactionInputError(
        "An entry had a kind that is neither 'message' nor 'digest'. Pass digests back exactly as this " +
          'module returned them.',
      );
    }
  }
}

/** Decide what compaction would do, without calling the summarizer. Pure and cheap. */
export function planCompaction(messages: readonly Message[], options: CompactOptions): CompactionPlan {
  const resolved = resolveOptions(options);
  validateTranscript(messages);
  return buildPlan(messages, resolved);
}

export async function compact(
  messages: readonly Message[],
  options: CompactOptions,
): Promise<CompactionResult> {
  const resolved = resolveOptions(options);
  validateTranscript(messages);
  const plan = buildPlan(messages, resolved);
  const unchanged = (reason: string, detail: string, action: CompactionAction, calls: number): CompactionResult => ({
    messages,
    action,
    reason,
    detail,
    tokensBefore: plan.tokensBefore,
    tokensAfter: plan.tokensBefore,
    triggerTokens: plan.triggerTokens,
    targetTokens: plan.targetTokens,
    generation: plan.generation,
    summarizerCalls: calls,
    digest: null,
  });

  if (plan.action !== 'compact' || plan.work === null) {
    return unchanged(plan.reason, plan.detail, plan.action, 0);
  }
  const work = plan.work;

  // The guarantee that gives this module its name: a digest never reaches the summarizer, so no
  // note is ever written from another note. Enforced here as well as in the type, because a
  // regression in the planner would otherwise be invisible until the prose had already drifted.
  for (const m of work.rawSpan) {
    if ((m as Message).kind !== 'message') {
      throw new CompactionInvariantError(
        'The compaction plan tried to summarize an entry that is not a raw message. Summarizing a digest ' +
          'would rewrite prose that was already a summary. This is a bug in compaction-carryover.',
      );
    }
  }

  let prose = '';
  let calls = 0;
  if (work.rawSpan.length > 0) {
    calls = 1;
    const request: SummaryRequest = {
      messages: work.rawSpan,
      maxTokens: work.summaryBudgetTokens,
      carryover: work.carryover,
      coversFrom: work.coversFrom,
      coversTo: work.coversTo,
    };
    const returned = await options.summarize(request);
    if (typeof returned !== 'string') {
      throw new CompactionConfigError(
        `The summarize callback returned ${typeof returned} rather than a string. The return value is placed ` +
          'directly into the digest, so anything else would be rendered as [object Object] into every later prompt.',
      );
    }
    prose = returned.trim();
    if (prose === '') {
      return unchanged(
        'summarizer-empty',
        'The summarize callback returned an empty string, so the span would have been replaced by a digest ' +
          'with no prose at all. The transcript was left untouched rather than losing the messages. Retry the ' +
          'summarizer or handle the failure at the call site.',
        'abort',
        calls,
      );
    }
  }

  const digest: Digest = {
    kind: 'digest',
    seq: work.coversTo,
    coversFrom: work.coversFrom,
    coversTo: work.coversTo,
    generation: work.generation,
    notes:
      work.rawSpan.length > 0
        ? [...work.notes, { text: prose, coversFrom: work.noteFrom, coversTo: work.noteTo }]
        : work.notes,
    droppedNotes: work.droppedNotes,
    carryover: work.carryover,
  };

  // The prose is the one quantity that was budgeted before it existed. Everything else in the
  // digest was measured from real text, so this is the only place the plan can turn out wrong,
  // and the answer is to discard the summary rather than return a transcript above target.
  const digestTokens = measure(renderDigest(digest), resolved.countTokens);
  const projected = work.fixedTokens + digestTokens;
  if (projected > plan.targetTokens) {
    return unchanged(
      'summarizer-overran',
      `The summary was allotted ${work.summaryBudgetTokens} tokens, and the finished digest measured ` +
        `${digestTokens} tokens, which puts the transcript at ${projected} against a target of ${plan.targetTokens}. ` +
        'Applying it would have left the transcript above target, so the transcript was left untouched. Make the ' +
        'summarizer respect the maxTokens it is given.',
      'abort',
      calls,
    );
  }

  const out: Message[] = [...work.pinnedBefore, digest, ...work.pinnedAfter, ...work.tail];
  const tokensAfter = totalTokens(out, resolved);
  if (tokensAfter > plan.targetTokens || tokensAfter >= plan.tokensBefore) {
    throw new CompactionInvariantError(
      `Compaction returned ${tokensAfter} tokens from ${plan.tokensBefore}, against a target of ` +
        `${plan.targetTokens}. The result must be both at or below the target and strictly smaller than the ` +
        'input, and every part of that total was measured before the messages were assembled, so this is a bug ' +
        'in compaction-carryover.',
    );
  }

  return {
    messages: out,
    action: 'compact',
    reason: 'compacted',
    detail: plan.detail,
    tokensBefore: plan.tokensBefore,
    tokensAfter,
    triggerTokens: plan.triggerTokens,
    targetTokens: plan.targetTokens,
    generation: digest.generation,
    summarizerCalls: calls,
    digest,
  };
}

/** Exported for callers that want to size a transcript with the same accounting compact() uses. */
export function measureTranscript(messages: readonly Message[], options: CompactOptions): number {
  const resolved = resolveOptions(options);
  validateTranscript(messages);
  return totalTokens(messages, resolved);
}

export { sizeOf };
