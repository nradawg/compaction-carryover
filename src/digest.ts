import type { Digest, DigestNote } from './types.js';

/**
 * The canonical text form of a digest. Sizing and output both go through this function, so the
 * number the planner budgeted against is the number the provider will actually be charged for.
 * Any change here changes both at once, which is the point.
 */
export function renderDigest(d: Digest): string {
  const lines: string[] = [];
  const dropped = d.droppedNotes > 0 ? `, ${d.droppedNotes} earlier note(s) dropped` : '';
  lines.push(`[compacted seq ${d.coversFrom}..${d.coversTo}, generation ${d.generation}${dropped}]`);
  if (d.carryover.ids.length > 0) lines.push(`ids: ${d.carryover.ids.map((r) => r.value).join(', ')}`);
  if (d.carryover.paths.length > 0) lines.push(`paths: ${d.carryover.paths.map((r) => r.value).join(', ')}`);
  for (const o of d.carryover.obligations) lines.push(`open (${o.kind}): ${o.text}`);
  for (const n of d.notes) lines.push(notePrefix(n.coversFrom, n.coversTo) + n.text);
  return lines.join('\n');
}

export function notePrefix(from: number, to: number): string {
  return `note ${from}..${to}: `;
}

/**
 * Prose is the lossy half of a digest, so it is bounded by dropping whole notes from the oldest
 * end. Rewriting the surviving notes into a shorter one would be the telephone game; dropping a
 * note is at least an honest and countable loss, and the ids and obligations it mentioned live
 * on in the carryover set.
 */
export function capNotes(notes: readonly DigestNote[], max: number): { kept: DigestNote[]; dropped: number } {
  if (max <= 0) return { kept: [], dropped: notes.length };
  if (notes.length <= max) return { kept: [...notes], dropped: 0 };
  return { kept: notes.slice(notes.length - max), dropped: notes.length - max };
}

/** Highest generation present in a transcript. Zero means nothing has been compacted yet. */
export function currentGeneration(messages: ReadonlyArray<{ kind: string; generation?: number }>): number {
  let g = 0;
  for (const m of messages) {
    if (m.kind === 'digest' && typeof m.generation === 'number' && m.generation > g) g = m.generation;
  }
  return g;
}
