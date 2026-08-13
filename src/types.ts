export type Role = 'system' | 'user' | 'assistant' | 'tool';

/** A message the caller actually exchanged with the model. Generation zero content. */
export interface RawMessage {
  readonly kind: 'message';
  /** Stable, strictly increasing position in the session. Digests reference these, so it must survive compaction. */
  readonly seq: number;
  readonly role: Role;
  readonly text: string;
  /**
   * Set on the assistant message that issued a tool call and on the tool message that answers it.
   * Required on tool messages: it is the only way to tell whether a call was ever answered.
   */
  readonly toolCallId?: string;
  /** Pinned messages are never summarized and never dropped. Use it for the system prompt. */
  readonly pinned?: boolean;
}

/** One paragraph of prose, written exactly once, from raw messages only. */
export interface DigestNote {
  readonly text: string;
  readonly coversFrom: number;
  readonly coversTo: number;
}

export interface CarryoverRef {
  readonly value: string;
  readonly kind: string;
  readonly firstSeq: number;
  readonly lastSeq: number;
}

export type ObligationKind = 'pending-tool-call' | 'checkbox' | 'marker';

export interface Obligation {
  readonly kind: ObligationKind;
  /** Normalized form used for discharge matching. Two spellings of the same task share a key. */
  readonly key: string;
  readonly text: string;
  readonly seq: number;
}

/**
 * The part of a digest that is extracted, not written. Set semantics, so merging two
 * digests is a union and never a rewrite.
 */
export interface Carryover {
  readonly ids: readonly CarryoverRef[];
  readonly paths: readonly CarryoverRef[];
  readonly obligations: readonly Obligation[];
}

/**
 * A compacted span. Generation 1 was summarized from raw messages. Generation 2 and above
 * were produced by merging digests structurally, which is why prose never degrades: notes
 * are copied byte for byte or dropped whole, never rewritten.
 */
export interface Digest {
  readonly kind: 'digest';
  /** Always equal to coversTo, so a digest sorts exactly where the span it replaced ended. */
  readonly seq: number;
  readonly coversFrom: number;
  readonly coversTo: number;
  readonly generation: number;
  readonly notes: readonly DigestNote[];
  readonly droppedNotes: number;
  readonly carryover: Carryover;
}

export type Message = RawMessage | Digest;

/** Everything the summarizer is allowed to see. Digests are structurally absent from this type. */
export interface SummaryRequest {
  readonly messages: readonly RawMessage[];
  readonly maxTokens: number;
  readonly carryover: Carryover;
  readonly coversFrom: number;
  readonly coversTo: number;
}

/** Thrown when the options passed to compact() cannot produce a well defined compaction. */
export class CompactionConfigError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'CompactionConfigError';
  }
}

/** Thrown when the transcript itself is malformed in a way that would make carryover a guess. */
export class CompactionInputError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'CompactionInputError';
  }
}

/** Thrown when this module breaks its own postcondition. Always a bug here, never caller error. */
export class CompactionInvariantError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'CompactionInvariantError';
  }
}
