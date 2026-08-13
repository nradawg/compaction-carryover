import type { Carryover, CarryoverRef, Obligation, ObligationKind, RawMessage } from './types.js';

interface Hit {
  readonly value: string;
  readonly kind: string;
  readonly start: number;
  readonly end: number;
}

const URL_RE = /\bhttps?:\/\/[^\s<>"'`)\]]+/g;
const WIN_PATH_RE = /(?<![A-Za-z0-9])[A-Za-z]:\\(?:[A-Za-z0-9_.@+-]+\\)*[A-Za-z0-9_.@+-]+/g;
const ABS_PATH_RE = /(?<![A-Za-z0-9_~.])\/(?:[A-Za-z0-9_.@+-]+\/)*[A-Za-z0-9_.@+-]+/g;
const REL_PATH_RE =
  /(?<![A-Za-z0-9_~./\\-])(?:\.{1,2}\/)?(?:[A-Za-z0-9_.@+-]+\/)+[A-Za-z0-9_.@+-]*\.[A-Za-z][A-Za-z0-9]{0,9}\b/g;

const UUID_RE = /\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b/g;
// The two lookaheads force at least one digit and at least one letter, which keeps English words
// spelled from hex characters and plain decimal numbers out of the id set.
const HEX_RE = /\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,64}\b/g;
// Requires a digit somewhere in the suffix. Without it this pattern eats ordinary hyphenated
// English ("well-known", "tool-calling") and the carryover set fills with noise.
const PREFIXED_RE = /\b[A-Za-z][A-Za-z0-9]{1,15}[-_](?=[A-Za-z0-9]*\d)[A-Za-z0-9]{4,64}\b/g;
const LABELLED_RE = /\b(?:[A-Za-z]{2,}Id|id|ID|uuid|UUID|guid)\s*[:=]\s*"?([A-Za-z0-9][A-Za-z0-9_-]{2,63})"?/g;
const ISSUE_RE = /(?<![A-Za-z0-9#])#(\d{2,9})\b/g;

/**
 * Carrying a live credential forward into a digest copies it into every later prompt and into
 * whatever log the digest lands in. These prefixes are dropped from the id set on sight. The
 * secret is still in the raw message; this only stops compaction from amplifying it.
 */
const CREDENTIAL_PREFIXES = [
  'sk_', 'pk_', 'rk_', 'ghp_', 'gho_', 'ghu_', 'ghs_', 'ghr_',
  'xoxb-', 'xoxa-', 'xoxp-', 'xoxs-', 'glpat-', 'npm_', 'shpat_', 'shppa_',
];

function looksLikeCredential(value: string): boolean {
  const lower = value.toLowerCase();
  return CREDENTIAL_PREFIXES.some((p) => lower.startsWith(p));
}

/**
 * Collects matches in priority order and discards any that overlap an already accepted match.
 * Without this a uuid also reports two fragments of itself through the prefixed id pattern, and
 * the same value shows up in the digest three times under three different kinds.
 */
function collect(text: string, patterns: ReadonlyArray<readonly [RegExp, string, number]>): Hit[] {
  const taken: Array<[number, number]> = [];
  const hits: Hit[] = [];
  for (const [re, kind, group] of patterns) {
    re.lastIndex = 0;
    let m: RegExpExecArray | null;
    while ((m = re.exec(text)) !== null) {
      if (m[0].length === 0) {
        re.lastIndex += 1;
        continue;
      }
      const whole = m[0];
      const captured = group === 0 ? whole : m[group];
      if (captured === undefined) continue;
      const offset = group === 0 ? 0 : whole.indexOf(captured);
      const start = m.index + (offset < 0 ? 0 : offset);
      const end = start + captured.length;
      if (taken.some(([s, e]) => start < e && s < end)) continue;
      taken.push([start, end]);
      hits.push({ value: captured, kind, start, end });
    }
  }
  return hits;
}

const TRAILING_PUNCTUATION = /[.,;:!?]+$/;

/**
 * Ids and paths are collected in two independent passes on purpose. A run id embedded in a URL
 * or in a log path is still the run id, and blocking it because the path claimed those characters
 * first would lose exactly the identifier the caller needs after compaction.
 */
export function extractRefs(text: string): { ids: Hit[]; paths: Hit[] } {
  const paths = collect(text, [
    [URL_RE, 'url', 0],
    [WIN_PATH_RE, 'windows-path', 0],
    [ABS_PATH_RE, 'absolute-path', 0],
    [REL_PATH_RE, 'relative-path', 0],
  ]).map((h) => ({ ...h, value: h.value.replace(TRAILING_PUNCTUATION, '') }));

  const ids = collect(text, [
    [UUID_RE, 'uuid', 0],
    [PREFIXED_RE, 'prefixed', 0],
    [HEX_RE, 'hex', 0],
    [LABELLED_RE, 'labelled', 1],
    [ISSUE_RE, 'issue', 1],
  ])
    .filter((h) => !looksLikeCredential(h.value))
    .map((h) => (h.kind === 'issue' ? { ...h, value: `#${h.value}` } : h));

  return { ids, paths: paths.filter((h) => h.value.length > 1) };
}

const CHECKBOX_RE = /^[ \t]*[-*][ \t]+\[([ xX])\][ \t]+(.+)$/gm;
const MARKER_RE = /^[ \t]*(TODO|FIXME|ACTION|NEXT)[ \t]*:[ \t]*(.+)$/gm;
const DONE_RE = /^[ \t]*DONE[ \t]*:[ \t]*(.+)$/gm;

export function normalizeObligation(text: string): string {
  return text.toLowerCase().replace(/\s+/g, ' ').trim().replace(/[.!?,;:]+$/, '');
}

function clip(text: string): string {
  const flat = text.replace(/\s+/g, ' ').trim();
  return flat.length > 120 ? `${flat.slice(0, 117)}...` : flat;
}

function eachMatch(re: RegExp, text: string, fn: (m: RegExpExecArray) => void): void {
  re.lastIndex = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(text)) !== null) fn(m);
}

/**
 * Obligations opened inside a set of messages. An unchecked box, a TODO style marker, and an
 * assistant tool call with no answer yet are all obligations the next turn has to honour.
 * There is deliberately no "I will" or "next I'll" detector: that reads intent out of prose,
 * which is the guessing this module exists to avoid.
 */
export function scanOpenings(messages: readonly RawMessage[]): Obligation[] {
  const out: Obligation[] = [];
  const push = (kind: ObligationKind, key: string, text: string, seq: number): void => {
    out.push({ kind, key, text: clip(text), seq });
  };
  for (const m of messages) {
    if (m.role === 'assistant' && m.toolCallId !== undefined && m.toolCallId !== '') {
      push('pending-tool-call', `tool:${m.toolCallId}`, `tool call ${m.toolCallId} has no result yet`, m.seq);
    }
    eachMatch(CHECKBOX_RE, m.text, (hit) => {
      const box = hit[1] ?? '';
      const body = hit[2] ?? '';
      if (box === ' ') push('checkbox', `task:${normalizeObligation(body)}`, body, m.seq);
    });
    eachMatch(MARKER_RE, m.text, (hit) => {
      const body = hit[2] ?? '';
      push('marker', `task:${normalizeObligation(body)}`, body, m.seq);
    });
  }
  return out;
}

/**
 * Discharges are scanned over the whole transcript, not only over the span being compacted.
 * An obligation closed by a message that is still sitting verbatim below the digest is not open,
 * and listing it as open would hand the model a false alarm it cannot check.
 */
export function scanDischarges(messages: readonly RawMessage[]): Set<string> {
  const closed = new Set<string>();
  for (const m of messages) {
    if (m.role === 'tool' && m.toolCallId !== undefined && m.toolCallId !== '') closed.add(`tool:${m.toolCallId}`);
    eachMatch(CHECKBOX_RE, m.text, (hit) => {
      const box = hit[1] ?? '';
      const body = hit[2] ?? '';
      if (box !== ' ') closed.add(`task:${normalizeObligation(body)}`);
    });
    eachMatch(DONE_RE, m.text, (hit) => {
      closed.add(`task:${normalizeObligation(hit[1] ?? '')}`);
    });
  }
  return closed;
}

// Length prefixed so no kind and value pair can collide with another. A raw separator byte
// would work too, but it makes the source file read as binary to every diff tool that sees it.
function refKey(r: { kind: string; value: string }): string {
  return `${r.kind.length}:${r.kind}${r.value}`;
}

function sortRefs(refs: CarryoverRef[]): CarryoverRef[] {
  return refs.sort((a, b) => (a.firstSeq - b.firstSeq) || (a.value < b.value ? -1 : a.value > b.value ? 1 : 0));
}

function foldRefs(groups: ReadonlyArray<readonly CarryoverRef[]>): CarryoverRef[] {
  const byKey = new Map<string, CarryoverRef>();
  for (const group of groups) {
    for (const ref of group) {
      const key = refKey(ref);
      const seen = byKey.get(key);
      if (seen === undefined) {
        byKey.set(key, ref);
      } else {
        byKey.set(key, {
          value: ref.value,
          kind: ref.kind,
          firstSeq: Math.min(seen.firstSeq, ref.firstSeq),
          lastSeq: Math.max(seen.lastSeq, ref.lastSeq),
        });
      }
    }
  }
  return sortRefs([...byKey.values()]);
}

/** Structural extraction over raw messages. Nothing here asks a model for anything. */
export function extractCarryover(messages: readonly RawMessage[], discharged: ReadonlySet<string>): Carryover {
  const idRefs: CarryoverRef[] = [];
  const pathRefs: CarryoverRef[] = [];
  for (const m of messages) {
    const { ids, paths } = extractRefs(m.text);
    for (const h of ids) idRefs.push({ value: h.value, kind: h.kind, firstSeq: m.seq, lastSeq: m.seq });
    for (const h of paths) pathRefs.push({ value: h.value, kind: h.kind, firstSeq: m.seq, lastSeq: m.seq });
  }
  return {
    ids: foldRefs([idRefs]),
    paths: foldRefs([pathRefs]),
    obligations: dedupeObligations(scanOpenings(messages), discharged),
  };
}

function dedupeObligations(all: readonly Obligation[], discharged: ReadonlySet<string>): Obligation[] {
  const byKey = new Map<string, Obligation>();
  for (const o of all) {
    if (discharged.has(o.key)) continue;
    const seen = byKey.get(o.key);
    if (seen === undefined || o.seq < seen.seq) byKey.set(o.key, o);
  }
  return [...byKey.values()].sort((a, b) => (a.seq - b.seq) || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
}

/**
 * Union of several carryover sets. This is what replaces re-summarizing: merging two digests
 * is a set operation on extracted facts, so the tenth merge holds the same ids as the first.
 */
export function mergeCarryover(parts: readonly Carryover[], discharged: ReadonlySet<string>): Carryover {
  return {
    ids: foldRefs(parts.map((p) => p.ids)),
    paths: foldRefs(parts.map((p) => p.paths)),
    obligations: dedupeObligations(parts.flatMap((p) => [...p.obligations]), discharged),
  };
}
