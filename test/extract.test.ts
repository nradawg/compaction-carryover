import { describe, expect, it } from 'vitest';
import {
  extractCarryover,
  extractRefs,
  mergeCarryover,
  normalizeObligation,
  scanDischarges,
  scanOpenings,
} from '../src/extract.js';
import type { Carryover, RawMessage } from '../src/types.js';

function msg(seq: number, text: string, extra: Partial<RawMessage> = {}): RawMessage {
  return { kind: 'message', seq, role: 'assistant', text, ...extra };
}

const idValues = (text: string): string[] => extractRefs(text).ids.map((h) => h.value);
const pathValues = (text: string): string[] => extractRefs(text).paths.map((h) => h.value);

describe('id extraction', () => {
  it('finds a uuid', () => {
    expect(idValues('run 550e8400-e29b-41d4-a716-446655440000 finished')).toContain(
      '550e8400-e29b-41d4-a716-446655440000',
    );
  });

  it('does not also report fragments of a uuid as prefixed ids', () => {
    // The naive version runs every pattern independently and reports e29b-41d4 as its own id.
    const ids = idValues('550e8400-e29b-41d4-a716-446655440000');
    expect(ids).toEqual(['550e8400-e29b-41d4-a716-446655440000']);
  });

  it('finds prefixed ids', () => {
    expect(idValues('order ord_88f21 shipped')).toContain('ord_88f21');
    expect(idValues('see PR-1420 for the fix')).toContain('PR-1420');
  });

  it('ignores ordinary hyphenated english', () => {
    const ids = idValues('this is a well-known tool-calling round-trip problem');
    expect(ids).toEqual([]);
  });

  it('ignores short suffixes such as utf-8 and sha-256', () => {
    expect(idValues('encoded as utf-8 and hashed with sha-256')).toEqual([]);
  });

  it('finds a hex commit', () => {
    expect(idValues('at commit a1b2c3d4e5')).toContain('a1b2c3d4e5');
  });

  it('rejects hex-looking words with no digits and numbers with no letters', () => {
    expect(idValues('the deadbeef case')).toEqual([]);
    expect(idValues('there were 1234567 rows')).toEqual([]);
  });

  it('finds labelled ids', () => {
    expect(idValues('id: 998877')).toContain('998877');
    expect(idValues('orderId: ab12cd')).toContain('ab12cd');
  });

  it('does not treat a word merely ending in id as a label', () => {
    expect(idValues('valid: true')).toEqual([]);
  });

  it('finds issue references', () => {
    expect(idValues('fixes #1420 today')).toContain('#1420');
  });

  it('drops credential shaped tokens instead of copying them into the digest', () => {
    // Assembled at runtime so no credential shaped literal ever exists in this file.
    const token = 'ghp' + '_' + 'a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8';
    const ids = idValues(`use ${token} for the api and ord_9912 for the order`);
    expect(ids).toContain('ord_9912');
    expect(ids.some((v) => v.includes('a1b2c3d4'))).toBe(false);
  });

  it('drops stripe shaped keys', () => {
    const token = 'sk' + '_' + 'test4eC39Hq';
    expect(idValues(`key ${token}`)).toEqual([]);
  });
});

describe('path extraction', () => {
  it('finds absolute posix paths', () => {
    expect(pathValues('wrote /srv/app/config.json')).toContain('/srv/app/config.json');
  });

  it('finds relative paths with an extension', () => {
    expect(pathValues('edit src/index.ts now')).toContain('src/index.ts');
  });

  it('keeps a multi dot filename whole', () => {
    expect(pathValues('see test/window.test.ts')).toContain('test/window.test.ts');
  });

  it('finds dot slash relative paths', () => {
    expect(pathValues('load ./a/b.json')).toContain('./a/b.json');
  });

  it('finds windows paths', () => {
    expect(pathValues('open C:\\Users\\nick\\out.log')).toContain('C:\\Users\\nick\\out.log');
  });

  it('finds urls and strips trailing sentence punctuation', () => {
    expect(pathValues('see https://example.com/a/b.')).toContain('https://example.com/a/b');
  });

  it('does not report the path inside a url a second time', () => {
    const paths = pathValues('https://example.com/a/b.ts');
    expect(paths).toEqual(['https://example.com/a/b.ts']);
  });

  it('does not mistake and/or or n/a for a path', () => {
    expect(pathValues('use and/or, n/a applies')).toEqual([]);
  });

  it('does not mistake a date for a path', () => {
    expect(pathValues('shipped 12/25/2026')).toEqual([]);
  });

  it('still reports an id that appears inside a path', () => {
    // Blocking it because the path claimed the characters first loses the run id entirely.
    const text = '/var/log/run-12ab/out.log';
    expect(pathValues(text)).toContain('/var/log/run-12ab/out.log');
    expect(idValues(text)).toContain('run-12ab');
  });
});

describe('obligations', () => {
  it('opens a pending tool call', () => {
    const opened = scanOpenings([msg(1, 'searching', { toolCallId: 'call_7' })]);
    expect(opened).toHaveLength(1);
    expect(opened[0]?.kind).toBe('pending-tool-call');
  });

  it('discharges a tool call with its result', () => {
    const closed = scanDischarges([
      { kind: 'message', seq: 2, role: 'tool', text: 'ok', toolCallId: 'call_7' },
    ]);
    expect(closed.has('tool:call_7')).toBe(true);
  });

  it('opens an unchecked box and not a checked one', () => {
    const opened = scanOpenings([msg(1, '- [ ] write the migration\n- [x] update the docs')]);
    expect(opened.map((o) => o.text)).toEqual(['write the migration']);
  });

  it('lets a checked box discharge a TODO written elsewhere', () => {
    const opened = scanOpenings([msg(1, 'TODO: Write the migration.')]);
    const closed = scanDischarges([msg(9, '- [x] write the migration')]);
    expect(opened[0] !== undefined && closed.has(opened[0].key)).toBe(true);
  });

  it('lets a DONE line discharge a marker', () => {
    const opened = scanOpenings([msg(1, 'ACTION: rotate the key')]);
    const closed = scanDischarges([msg(4, 'DONE: rotate the key')]);
    expect(opened[0] !== undefined && closed.has(opened[0].key)).toBe(true);
  });

  it('normalizes case, spacing and trailing punctuation', () => {
    expect(normalizeObligation('  Write   the  migration. ')).toBe('write the migration');
  });

  it('does not invent obligations from prose intent', () => {
    // "I will" style detection reads intent out of prose, which is the guessing this avoids.
    expect(scanOpenings([msg(1, 'I will rotate the key next and then I plan to redeploy')])).toEqual([]);
  });

  it('recognises FIXME and NEXT markers', () => {
    const opened = scanOpenings([msg(1, 'FIXME: leaky handle\nNEXT: bump the version')]);
    expect(opened).toHaveLength(2);
  });
});

describe('carryover assembly', () => {
  const messages: RawMessage[] = [
    msg(1, 'opened ord_88f21 in /srv/app/orders.json', { role: 'user' }),
    msg(2, 'calling search', { toolCallId: 'call_1' }),
    { kind: 'message', seq: 3, role: 'tool', text: 'found', toolCallId: 'call_1' },
    msg(4, 'TODO: refund ord_88f21'),
  ];

  it('collects ids, paths and open obligations', () => {
    const c = extractCarryover(messages, scanDischarges(messages));
    expect(c.ids.map((r) => r.value)).toEqual(['ord_88f21']);
    expect(c.paths.map((r) => r.value)).toEqual(['/srv/app/orders.json']);
    expect(c.obligations.map((o) => o.kind)).toEqual(['marker']);
  });

  it('does not carry a tool call that was answered', () => {
    const c = extractCarryover(messages, scanDischarges(messages));
    expect(c.obligations.some((o) => o.kind === 'pending-tool-call')).toBe(false);
  });

  it('carries a tool call that was never answered', () => {
    const open = [...messages, msg(5, 'calling fetch', { toolCallId: 'call_2' })];
    const c = extractCarryover(open, scanDischarges(open));
    expect(c.obligations.some((o) => o.key === 'tool:call_2')).toBe(true);
  });

  it('records first and last sighting of a repeated id', () => {
    const repeated = [msg(1, 'ord_88f21'), msg(2, 'nothing'), msg(3, 'ord_88f21 again')];
    const c = extractCarryover(repeated, new Set());
    expect(c.ids[0]?.firstSeq).toBe(1);
    expect(c.ids[0]?.lastSeq).toBe(3);
  });
});

describe('carryover merging', () => {
  const a: Carryover = extractCarryover([msg(1, 'ord_1a2b3c in /a/b.json')], new Set());
  const b: Carryover = extractCarryover([msg(2, 'ord_1a2b3c and ord_9z8y7x')], new Set());

  it('is a union, not a rewrite', () => {
    const m = mergeCarryover([a, b], new Set());
    expect(m.ids.map((r) => r.value).sort()).toEqual(['ord_1a2b3c', 'ord_9z8y7x']);
    expect(m.paths.map((r) => r.value)).toEqual(['/a/b.json']);
  });

  it('is idempotent when merged with itself', () => {
    const once = mergeCarryover([a, b], new Set());
    const twice = mergeCarryover([once, once], new Set());
    expect(twice).toEqual(once);
  });

  it('keeps the earliest sighting across parts', () => {
    const m = mergeCarryover([b, a], new Set());
    expect(m.ids.find((r) => r.value === 'ord_1a2b3c')?.firstSeq).toBe(1);
  });

  it('applies discharges recorded after the fact', () => {
    const withTask = extractCarryover([msg(1, 'TODO: rotate the key')], new Set());
    expect(withTask.obligations).toHaveLength(1);
    const closed = scanDischarges([msg(20, 'DONE: rotate the key')]);
    expect(mergeCarryover([withTask], closed).obligations).toHaveLength(0);
  });

  it('survives an empty parts list', () => {
    const m = mergeCarryover([], new Set());
    expect(m).toEqual({ ids: [], paths: [], obligations: [] });
  });
});
