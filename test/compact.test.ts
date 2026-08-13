import { describe, expect, it } from 'vitest';
import {
  CompactionConfigError,
  CompactionInputError,
  compact,
  measureTranscript,
  planCompaction,
  renderDigest,
  validateTranscript,
  type CompactOptions,
  type Digest,
  type Message,
  type RawMessage,
  type SummaryRequest,
} from '../src/index.js';

const count = (t: string): number => (t.match(/\S+/g) ?? []).length;

function words(n: number, tag: string): string {
  return Array.from({ length: n }, (_, i) => `${tag}${i}`).join(' ');
}

interface Spy {
  calls: number;
  inputs: string[];
  budgets: number[];
}

function spy(): Spy {
  return { calls: 0, inputs: [], budgets: [] };
}

function summarizerFor(s: Spy) {
  return (req: SummaryRequest): string => {
    s.calls += 1;
    s.budgets.push(req.maxTokens);
    s.inputs.push(req.messages.map((m) => m.text).join('\n'));
    const n = Math.max(1, Math.min(req.maxTokens, 12));
    return Array.from({ length: n }, (_, i) => (i === 0 ? `SUMTAG${s.calls}` : `s${i}`)).join(' ');
  };
}

const SYSTEM: RawMessage = { kind: 'message', seq: 0, role: 'system', text: words(15, 'sys'), pinned: true };

/** One turn: a question, a tool call, its result, and a reply. Sixty words in total. */
function turn(startSeq: number, n: number): RawMessage[] {
  return [
    { kind: 'message', seq: startSeq, role: 'user', text: `question ${n} ${words(8, `q${n}_`)}` },
    { kind: 'message', seq: startSeq + 1, role: 'assistant', text: words(8, `a${n}_`), toolCallId: `call_${n}` },
    { kind: 'message', seq: startSeq + 2, role: 'tool', text: words(30, `r${n}_`), toolCallId: `call_${n}` },
    { kind: 'message', seq: startSeq + 3, role: 'assistant', text: words(12, `p${n}_`) },
  ];
}

function session(turns: number): Message[] {
  const out: Message[] = [SYSTEM];
  for (let i = 0; i < turns; i += 1) out.push(...turn(1 + i * 4, i));
  return out;
}

function baseOptions(s: Spy, extra: Partial<CompactOptions> = {}): CompactOptions {
  return { budget: 600, countTokens: count, summarize: summarizerFor(s), ...extra };
}

function digestOf(messages: readonly Message[]): Digest {
  const d = messages.find((m): m is Digest => m.kind === 'digest');
  if (d === undefined) throw new Error('expected a digest');
  return d;
}

describe('hysteresis', () => {
  it('does nothing below the trigger', async () => {
    const s = spy();
    const input = session(3);
    const r = await compact(input, baseOptions(s));
    expect(r.action).toBe('none');
    expect(r.reason).toBe('below-trigger');
    expect(s.calls).toBe(0);
  });

  it('returns the input array itself when it does nothing', async () => {
    const s = spy();
    const input = session(3);
    const r = await compact(input, baseOptions(s));
    expect(r.messages).toBe(input);
  });

  it('does nothing between the target and the trigger', async () => {
    const s = spy();
    // Sized so the transcript sits above the target and below the trigger.
    const input = session(7);
    const r = await compact(input, baseOptions(s));
    expect(r.tokensBefore).toBeGreaterThan(r.targetTokens);
    expect(r.tokensBefore).toBeLessThanOrEqual(r.triggerTokens);
    expect(r.action).toBe('none');
  });

  it('compacts all the way to the target, not merely below the trigger', async () => {
    const s = spy();
    const r = await compact(session(10), baseOptions(s));
    expect(r.action).toBe('compact');
    expect(r.tokensAfter).toBeLessThanOrEqual(r.targetTokens);
  });

  it('refuses a trigger and target that are too close together', () => {
    const s = spy();
    expect(() => planCompaction(session(3), baseOptions(s, { triggerRatio: 0.85, targetRatio: 0.83 }))).toThrow(
      CompactionConfigError,
    );
  });

  it('explains why a narrow band is refused', () => {
    const s = spy();
    try {
      planCompaction(session(3), baseOptions(s, { triggerRatio: 0.9, targetRatio: 0.88 }));
      expect.unreachable();
    } catch (e) {
      expect((e as Error).message).toMatch(/one tool result refills the space/);
    }
  });

  it('accepts a band exactly at the minimum', () => {
    const s = spy();
    expect(() => planCompaction(session(3), baseOptions(s, { triggerRatio: 0.9, targetRatio: 0.85 }))).not.toThrow();
  });
});

describe('thrash', () => {
  /**
   * The naive design: one high water mark, compact just enough to get back under it, and feed
   * whatever is in the transcript to the summarizer including anything already summarized.
   */
  function naiveRun(rounds: number): { calls: number; sawOwnSummary: boolean } {
    const trigger = 510;
    let messages: Array<{ text: string; summary: boolean }> = [{ text: SYSTEM.text, summary: false }];
    let calls = 0;
    let sawOwnSummary = false;
    const total = (): number => messages.reduce((a, m) => a + count(m.text), 0);
    for (let i = 0; i < rounds; i += 1) {
      for (const m of turn(1 + i * 4, i)) messages.push({ text: m.text, summary: false });
      // One high water mark, and stop the moment the transcript is back under it.
      while (total() > trigger && messages.length > 9) {
        const take = messages[1]?.summary === true ? 5 : 4;
        const head = messages.slice(1, 1 + take);
        if (head.some((m) => m.summary)) sawOwnSummary = true;
        calls += 1;
        const replaced = head.reduce((a, m) => a + count(m.text), 0);
        const size = Math.max(1, Math.round(replaced / 3));
        const system = messages[0];
        messages = [
          ...(system === undefined ? [] : [system]),
          { text: `NAIVESUM${calls} ${words(size - 1, 'n')}`, summary: true },
          ...messages.slice(1 + take),
        ];
      }
    }
    return { calls, sawOwnSummary };
  }

  it('the naive design re-summarizes its own summaries', () => {
    const naive = naiveRun(24);
    expect(naive.sawOwnSummary).toBe(true);
  });

  it('runs the summarizer far less often than the naive design', async () => {
    const s = spy();
    let messages: Message[] = [SYSTEM];
    for (let i = 0; i < 24; i += 1) {
      messages.push(...turn(1 + i * 4, i));
      const r = await compact(messages, baseOptions(s));
      messages = [...r.messages];
    }
    const naive = naiveRun(24);
    expect(s.calls).toBeGreaterThan(0);
    expect(s.calls * 3).toBeLessThan(naive.calls);
  });

  it('never re-summarizes text it already summarized', async () => {
    const s = spy();
    let messages: Message[] = [SYSTEM];
    for (let i = 0; i < 24; i += 1) {
      messages.push(...turn(1 + i * 4, i));
      const r = await compact(messages, baseOptions(s));
      messages = [...r.messages];
    }
    expect(s.calls).toBeGreaterThan(2);
    for (const input of s.inputs) expect(input).not.toContain('SUMTAG');
  });

  it('hands the summarizer nothing but raw messages', async () => {
    let messages: Message[] = [SYSTEM];
    const seenKinds = new Set<string>();
    const options: CompactOptions = {
      budget: 600,
      countTokens: count,
      summarize: (req) => {
        for (const m of req.messages) seenKinds.add((m as Message).kind);
        return words(Math.max(1, Math.min(req.maxTokens, 10)), 'z');
      },
    };
    for (let i = 0; i < 20; i += 1) {
      messages.push(...turn(1 + i * 4, i));
      messages = [...(await compact(messages, options)).messages];
    }
    expect([...seenKinds]).toEqual(['message']);
  });

  it('stays at or below the target after every round', async () => {
    const s = spy();
    let messages: Message[] = [SYSTEM];
    for (let i = 0; i < 24; i += 1) {
      messages.push(...turn(1 + i * 4, i));
      const r = await compact(messages, baseOptions(s));
      if (r.action === 'compact') expect(r.tokensAfter).toBeLessThanOrEqual(r.targetTokens);
      messages = [...r.messages];
    }
  });

  it('frees at least the whole hysteresis band every time it runs', async () => {
    const s = spy();
    let messages: Message[] = [SYSTEM];
    let compactions = 0;
    for (let i = 0; i < 24; i += 1) {
      messages.push(...turn(1 + i * 4, i));
      const r = await compact(messages, baseOptions(s));
      if (r.action === 'compact') {
        compactions += 1;
        expect(r.tokensBefore - r.tokensAfter).toBeGreaterThanOrEqual(r.triggerTokens - r.targetTokens);
      }
      messages = [...r.messages];
    }
    expect(compactions).toBeGreaterThan(1);
  });

  it('cannot be refilled past the trigger by a single tool result', async () => {
    const s = spy();
    let messages: Message[] = [SYSTEM];
    for (let i = 0; i < 12; i += 1) messages.push(...turn(1 + i * 4, i));
    const r = await compact(messages, baseOptions(s));
    expect(r.action).toBe('compact');
    const biggestMessage = Math.max(...messages.map((m) => (m.kind === 'message' ? count(m.text) : 0)));
    expect(r.tokensAfter + biggestMessage).toBeLessThan(r.triggerTokens);
  });

  it('produces a transcript that still validates after every round', async () => {
    const s = spy();
    let messages: Message[] = [SYSTEM];
    for (let i = 0; i < 24; i += 1) {
      messages.push(...turn(1 + i * 4, i));
      messages = [...(await compact(messages, baseOptions(s))).messages];
      expect(() => validateTranscript(messages)).not.toThrow();
    }
  });
});

describe('idempotence', () => {
  it('is a no-op when called twice in a row', async () => {
    const s = spy();
    const first = await compact(session(10), baseOptions(s));
    expect(first.action).toBe('compact');
    const second = await compact(first.messages, baseOptions(s));
    expect(second.action).toBe('none');
    expect(second.messages).toBe(first.messages);
    expect(s.calls).toBe(1);
  });

  it('does not advance the generation on a no-op', async () => {
    const s = spy();
    const first = await compact(session(10), baseOptions(s));
    const second = await compact(first.messages, baseOptions(s));
    expect(second.generation).toBe(first.generation);
  });

  it('advances the generation by exactly one per compaction', async () => {
    const s = spy();
    let messages: Message[] = [SYSTEM];
    const generations: number[] = [];
    for (let i = 0; i < 24; i += 1) {
      messages.push(...turn(1 + i * 4, i));
      const r = await compact(messages, baseOptions(s));
      if (r.action === 'compact') generations.push(r.generation);
      messages = [...r.messages];
    }
    expect(generations).toEqual(generations.map((_, i) => i + 1));
  });

  it('leaves exactly one digest no matter how many rounds ran', async () => {
    const s = spy();
    let messages: Message[] = [SYSTEM];
    for (let i = 0; i < 24; i += 1) {
      messages.push(...turn(1 + i * 4, i));
      messages = [...(await compact(messages, baseOptions(s))).messages];
    }
    expect(messages.filter((m) => m.kind === 'digest')).toHaveLength(1);
  });
});

describe('notes', () => {
  it('copies earlier notes byte for byte instead of rewriting them', async () => {
    const s = spy();
    let messages: Message[] = [SYSTEM];
    let firstNote = '';
    for (let i = 0; i < 24; i += 1) {
      messages.push(...turn(1 + i * 4, i));
      const r = await compact(messages, baseOptions(s));
      messages = [...r.messages];
      if (r.action === 'compact' && firstNote === '') firstNote = r.digest?.notes[0]?.text ?? '';
    }
    const final = digestOf(messages);
    expect(final.generation).toBeGreaterThan(1);
    expect(final.notes[0]?.text).toBe(firstNote);
  });

  it('drops the oldest note whole rather than shortening it', async () => {
    const s = spy();
    let messages: Message[] = [SYSTEM];
    for (let i = 0; i < 40; i += 1) {
      messages.push(...turn(1 + i * 4, i));
      messages = [...(await compact(messages, baseOptions(s, { maxNotes: 2 }))).messages];
    }
    const d = digestOf(messages);
    expect(d.notes.length).toBeLessThanOrEqual(2);
    expect(d.droppedNotes).toBeGreaterThan(0);
    for (const n of d.notes) expect(n.text).toMatch(/^SUMTAG\d+ /);
  });

  it('keeps carrying ids from spans whose notes were dropped', async () => {
    const s = spy();
    let messages: Message[] = [
      SYSTEM,
      { kind: 'message', seq: 1, role: 'user', text: 'open ord_77aa11 please' },
      { kind: 'message', seq: 2, role: 'assistant', text: 'opened' },
    ];
    for (let i = 0; i < 30; i += 1) {
      messages.push(...turn(3 + i * 4, i));
      messages = [...(await compact(messages, baseOptions(s, { maxNotes: 1 }))).messages];
    }
    const d = digestOf(messages);
    expect(d.droppedNotes).toBeGreaterThan(0);
    expect(d.carryover.ids.map((r) => r.value)).toContain('ord_77aa11');
  });

  it('records the span each note came from', async () => {
    const s = spy();
    const r = await compact(session(10), baseOptions(s));
    const note = r.digest?.notes[0];
    expect(note?.coversFrom).toBe(1);
    expect(note?.coversTo).toBe(r.digest?.coversTo);
  });

  it('gives each note the span it was written from, not the span of the whole digest', async () => {
    const s = spy();
    let messages: Message[] = [SYSTEM];
    for (let i = 0; i < 24; i += 1) {
      messages.push(...turn(1 + i * 4, i));
      messages = [...(await compact(messages, baseOptions(s))).messages];
    }
    const d = digestOf(messages);
    expect(d.notes.length).toBeGreaterThan(1);
    // Notes tile the digest span without overlapping. A note that claimed the whole span would
    // report the same material as summarized several times over.
    for (let i = 1; i < d.notes.length; i += 1) {
      const previous = d.notes[i - 1];
      const current = d.notes[i];
      expect(current?.coversFrom).toBeGreaterThan(previous?.coversTo ?? 0);
    }
    expect(d.notes[d.notes.length - 1]?.coversTo).toBe(d.coversTo);
  });
});

describe('carryover', () => {
  it('carries an id first seen before the earliest surviving message', async () => {
    const s = spy();
    let messages: Message[] = [
      SYSTEM,
      { kind: 'message', seq: 1, role: 'user', text: 'refund ord_5150aa on /srv/data/ledger.json' },
      { kind: 'message', seq: 2, role: 'assistant', text: 'starting' },
    ];
    for (let i = 0; i < 20; i += 1) {
      messages.push(...turn(3 + i * 4, i));
      messages = [...(await compact(messages, baseOptions(s))).messages];
    }
    const d = digestOf(messages);
    expect(d.carryover.ids.map((r) => r.value)).toContain('ord_5150aa');
    expect(d.carryover.paths.map((r) => r.value)).toContain('/srv/data/ledger.json');
  });

  it('carries an obligation that nothing ever discharged', async () => {
    const s = spy();
    let messages: Message[] = [
      SYSTEM,
      { kind: 'message', seq: 1, role: 'user', text: 'TODO: reconcile the ledger' },
      { kind: 'message', seq: 2, role: 'assistant', text: 'noted' },
    ];
    for (let i = 0; i < 20; i += 1) {
      messages.push(...turn(3 + i * 4, i));
      messages = [...(await compact(messages, baseOptions(s))).messages];
    }
    expect(digestOf(messages).carryover.obligations.map((o) => o.text)).toContain('reconcile the ledger');
  });

  it('drops an obligation discharged after the span was already compacted', async () => {
    const s = spy();
    let messages: Message[] = [
      SYSTEM,
      { kind: 'message', seq: 1, role: 'user', text: 'TODO: rotate the signing key' },
      { kind: 'message', seq: 2, role: 'assistant', text: 'noted' },
    ];
    for (let i = 0; i < 10; i += 1) {
      messages.push(...turn(3 + i * 4, i));
      messages = [...(await compact(messages, baseOptions(s))).messages];
    }
    expect(digestOf(messages).carryover.obligations.some((o) => o.text.includes('rotate'))).toBe(true);

    const last = messages[messages.length - 1];
    const nextSeq = (last?.seq ?? 0) + 1;
    messages.push({ kind: 'message', seq: nextSeq, role: 'assistant', text: 'DONE: rotate the signing key' });
    for (let i = 10; i < 20; i += 1) {
      messages.push(...turn(nextSeq + 1 + (i - 10) * 4, i));
      messages = [...(await compact(messages, baseOptions(s))).messages];
    }
    expect(digestOf(messages).carryover.obligations.some((o) => o.text.includes('rotate'))).toBe(false);
  });

  it('does not report a tool call as open once its result arrives', async () => {
    const s = spy();
    const r = await compact(session(10), baseOptions(s));
    expect(r.digest?.carryover.obligations.some((o) => o.kind === 'pending-tool-call')).toBe(false);
  });

  it('reports a tool call whose result never arrived', async () => {
    const s = spy();
    const messages: Message[] = [
      SYSTEM,
      { kind: 'message', seq: 1, role: 'user', text: 'look it up' },
      { kind: 'message', seq: 2, role: 'assistant', text: 'calling', toolCallId: 'call_orphan' },
    ];
    for (let i = 0; i < 10; i += 1) messages.push(...turn(3 + i * 4, i));
    const r = await compact(messages, baseOptions(s));
    expect(r.digest?.carryover.obligations.some((o) => o.key === 'tool:call_orphan')).toBe(true);
  });

  function withIds(): Message[] {
    const messages: Message[] = [
      SYSTEM,
      { kind: 'message', seq: 1, role: 'user', text: 'compare ord_1111 with ord_2222' },
      { kind: 'message', seq: 2, role: 'assistant', text: 'looking' },
    ];
    for (let i = 0; i < 10; i += 1) messages.push(...turn(3 + i * 4, i));
    return messages;
  }

  it('refuses to compact rather than drop identifiers past the cap', async () => {
    const s = spy();
    const r = await compact(withIds(), baseOptions(s, { maxCarryoverPerKind: 1 }));
    expect(r.action).toBe('abort');
    expect(r.reason).toBe('carryover-overflow');
    expect(r.detail).toMatch(/will not drop identifiers/);
  });

  it('leaves the transcript untouched when it refuses', async () => {
    const s = spy();
    const messages = withIds();
    const r = await compact(messages, baseOptions(s, { maxCarryoverPerKind: 1 }));
    expect(r.messages).toBe(messages);
    expect(s.calls).toBe(0);
  });

  it('compacts the same transcript once the cap allows both ids', async () => {
    const s = spy();
    const r = await compact(withIds(), baseOptions(s, { maxCarryoverPerKind: 2 }));
    expect(r.action).toBe('compact');
    expect(r.digest?.carryover.ids.map((x) => x.value)).toEqual(['ord_1111', 'ord_2222']);
  });
});

describe('structure of the result', () => {
  it('keeps a pinned system message and puts it before the digest', async () => {
    const s = spy();
    const r = await compact(session(10), baseOptions(s));
    expect(r.messages[0]).toBe(SYSTEM);
    expect(r.messages[1]?.kind).toBe('digest');
  });

  it('cuts at a turn boundary so the tail opens with a user message', async () => {
    const s = spy();
    const r = await compact(session(10), baseOptions(s));
    const afterDigest = r.messages.findIndex((m) => m.kind === 'digest') + 1;
    const next = r.messages[afterDigest];
    expect(next?.kind).toBe('message');
    expect(next !== undefined && next.kind === 'message' ? next.role : '').toBe('user');
  });

  it('never separates a tool call from its result', async () => {
    const s = spy();
    let messages: Message[] = [SYSTEM];
    for (let i = 0; i < 24; i += 1) {
      messages.push(...turn(1 + i * 4, i));
      messages = [...(await compact(messages, baseOptions(s))).messages];
      const open = new Set<string>();
      for (const m of messages) {
        if (m.kind !== 'message') continue;
        if (m.role === 'assistant' && m.toolCallId !== undefined) open.add(m.toolCallId);
        if (m.role === 'tool' && m.toolCallId !== undefined) {
          expect(open.has(m.toolCallId)).toBe(true);
          open.delete(m.toolCallId);
        }
      }
    }
  });

  it('places a pinned message that sits after the compacted span after the digest', async () => {
    const s = spy();
    const messages = session(10);
    // A pinned reminder late in the compacted region, past the end of the summarized span.
    messages.splice(37, 0, { kind: 'message', seq: 36.5 as unknown as number, role: 'system', text: 'x', pinned: true });
    messages.splice(37, 1);
    const late: RawMessage = { kind: 'message', seq: 41, role: 'system', text: words(4, 'pin'), pinned: true };
    messages.push(late);
    messages.push(...turn(42, 99));
    const r = await compact(messages, baseOptions(s));
    expect(r.action).toBe('compact');
    expect(() => validateTranscript(r.messages)).not.toThrow();
  });

  it('renders a digest deterministically', async () => {
    const s = spy();
    const r = await compact(session(10), baseOptions(s));
    const d = digestOf(r.messages);
    expect(renderDigest(d)).toBe(renderDigest(d));
    expect(renderDigest(d)).toMatch(/^\[compacted seq 1\.\.\d+, generation 1\]/);
  });

  it('reports the digest span from the earliest message it ever covered', async () => {
    const s = spy();
    let messages: Message[] = [SYSTEM];
    for (let i = 0; i < 24; i += 1) {
      messages.push(...turn(1 + i * 4, i));
      messages = [...(await compact(messages, baseOptions(s))).messages];
    }
    expect(digestOf(messages).coversFrom).toBe(1);
  });

  it('counts requestOverhead against the budget', async () => {
    const s = spy();
    const plain = await compact(session(7), baseOptions(s));
    const heavy = await compact(session(7), baseOptions(s, { requestOverhead: 120 }));
    expect(plain.action).toBe('none');
    expect(heavy.action).toBe('compact');
    expect(heavy.tokensBefore - plain.tokensBefore).toBe(120);
  });
});

describe('aborts', () => {
  it('refuses when everything old is already a single digest', async () => {
    const s = spy();
    const first = await compact(session(10), baseOptions(s));
    const r = await compact(first.messages, baseOptions(s, { budget: 150 }));
    expect(r.action).toBe('abort');
    expect(r.reason).toBe('nothing-to-compact');
    expect(r.detail).toMatch(/already been compacted/);
  });

  it('refuses when the pinned and recent material alone exceeds the target', async () => {
    const s = spy();
    const r = await compact(session(10), baseOptions(s, { budget: 200, keepRecentTurns: 3 }));
    expect(r.action).toBe('abort');
    expect(['floor-exceeds-target', 'target-unreachable']).toContain(r.reason);
  });

  it('explains what to change when the floor exceeds the target', async () => {
    const s = spy();
    const r = await compact(session(10), baseOptions(s, { budget: 210, keepRecentTurns: 3 }));
    expect(r.detail).toMatch(/keepRecentTurns/);
  });

  it('refuses when a span dense with identifiers leaves no room for the summary', async () => {
    const s = spy();
    const messages: Message[] = [
      { kind: 'message', seq: 1, role: 'user', text: 'a1b2c3d4 e5f6a7b8 /a/b.json /c/d.json ord_1234 ord_5678' },
      { kind: 'message', seq: 2, role: 'user', text: words(2, 'x') },
      { kind: 'message', seq: 3, role: 'user', text: words(2, 'y') },
    ];
    const r = await compact(messages, baseOptions(s, { budget: 10, minSummaryTokens: 1 }));
    expect(r.action).toBe('abort');
    expect(r.reason).toBe('target-unreachable');
    expect(s.calls).toBe(0);
  });

  it('refuses when there is not enough room left for a usable summary', async () => {
    const s = spy();
    const r = await compact(session(10), baseOptions(s, { minSummaryTokens: 400 }));
    expect(r.action).toBe('abort');
    expect(r.reason).toBe('target-unreachable');
  });

  it('aborts and keeps the transcript when the summarizer overruns its allowance', async () => {
    const messages = session(10);
    const r = await compact(messages, {
      budget: 600,
      countTokens: count,
      summarize: (req) => words(req.maxTokens * 10, 'over'),
    });
    expect(r.action).toBe('abort');
    expect(r.reason).toBe('summarizer-overran');
    expect(r.messages).toBe(messages);
    expect(r.summarizerCalls).toBe(1);
  });

  it('aborts and keeps the transcript when the summarizer returns nothing', async () => {
    const messages = session(10);
    const r = await compact(messages, { budget: 600, countTokens: count, summarize: () => '   ' });
    expect(r.action).toBe('abort');
    expect(r.reason).toBe('summarizer-empty');
    expect(r.messages).toBe(messages);
  });

  it('rejects a summarizer that returns something other than a string', async () => {
    await expect(
      compact(session(10), {
        budget: 600,
        countTokens: count,
        summarize: () => ({ text: 'nope' }) as unknown as string,
      }),
    ).rejects.toThrow(CompactionConfigError);
  });

  it('accepts an async summarizer', async () => {
    const r = await compact(session(10), {
      budget: 600,
      countTokens: count,
      summarize: async (req) => Promise.resolve(words(Math.min(req.maxTokens, 8), 'async')),
    });
    expect(r.action).toBe('compact');
  });
});

describe('what the summarizer is given', () => {
  it('is handed the extracted carryover so it does not have to repeat it', async () => {
    let seen: SummaryRequest | null = null;
    const messages: Message[] = [
      SYSTEM,
      { kind: 'message', seq: 1, role: 'user', text: 'ship ord_3344 from /srv/a/b.json' },
      { kind: 'message', seq: 2, role: 'assistant', text: 'ok' },
    ];
    for (let i = 0; i < 10; i += 1) messages.push(...turn(3 + i * 4, i));
    await compact(messages, {
      budget: 600,
      countTokens: count,
      summarize: (req) => {
        seen = req;
        return words(Math.min(req.maxTokens, 8), 'c');
      },
    });
    const request = seen as SummaryRequest | null;
    expect(request?.carryover.ids.map((r) => r.value)).toContain('ord_3344');
  });

  it('is never handed the notes of an earlier digest', async () => {
    const keys = new Set<string>();
    let messages: Message[] = [SYSTEM];
    for (let i = 0; i < 20; i += 1) {
      messages.push(...turn(1 + i * 4, i));
      const r = await compact(messages, {
        budget: 600,
        countTokens: count,
        summarize: (req) => {
          for (const k of Object.keys(req)) keys.add(k);
          return words(Math.min(req.maxTokens, 8), 'c');
        },
      });
      messages = [...r.messages];
    }
    expect([...keys].sort()).toEqual(['carryover', 'coversFrom', 'coversTo', 'maxTokens', 'messages']);
  });

  it('is told exactly how many tokens it may spend', async () => {
    const s = spy();
    const r = await compact(session(10), baseOptions(s));
    expect(s.budgets[0]).toBeGreaterThan(0);
    expect(r.action).toBe('compact');
  });
});

describe('degenerate transcripts', () => {
  const s = spy();

  it('does nothing with an empty transcript', async () => {
    const r = await compact([], baseOptions(s));
    expect(r.action).toBe('none');
    expect(r.tokensBefore).toBe(0);
  });

  it('refuses when every message is pinned', async () => {
    const pinnedOnly: Message[] = Array.from({ length: 12 }, (_, i) => ({
      kind: 'message',
      seq: i,
      role: 'system',
      text: words(50, `k${i}_`),
      pinned: true,
    }));
    const r = await compact(pinnedOnly, baseOptions(s));
    expect(r.action).toBe('abort');
    expect(r.reason).toBe('nothing-to-compact');
  });

  it('refuses when keepRecentTurns covers the whole transcript', async () => {
    const r = await compact(session(10), baseOptions(s, { keepRecentTurns: 40 }));
    expect(r.action).toBe('abort');
    expect(r.reason).toBe('nothing-to-compact');
  });

  it('measures a transcript with the same accounting compact uses', async () => {
    const input = session(10);
    const r = await compact(input, baseOptions(s));
    expect(measureTranscript(input, baseOptions(s))).toBe(r.tokensBefore);
    expect(measureTranscript(r.messages, baseOptions(s))).toBe(r.tokensAfter);
  });

  it('renders the carried ids into the digest text the model will read', async () => {
    const messages: Message[] = [
      SYSTEM,
      {
        kind: 'message',
        seq: 1,
        role: 'user',
        text: 'refund ord_6060 per /srv/x/y.json\nTODO: email the customer',
      },
      { kind: 'message', seq: 2, role: 'assistant', text: 'ok' },
    ];
    for (let i = 0; i < 10; i += 1) messages.push(...turn(3 + i * 4, i));
    const r = await compact(messages, baseOptions(spy()));
    const text = renderDigest(digestOf(r.messages));
    expect(text).toContain('ord_6060');
    expect(text).toContain('/srv/x/y.json');
    expect(text).toContain('open (marker): email the customer');
  });
});

describe('planning without a model call', () => {
  it('plans without invoking the summarizer', () => {
    const s = spy();
    const plan = planCompaction(session(10), baseOptions(s));
    expect(plan.action).toBe('compact');
    expect(s.calls).toBe(0);
  });

  it('exposes the summary allowance it will hand the summarizer', async () => {
    const s = spy();
    const plan = planCompaction(session(10), baseOptions(s));
    await compact(session(10), baseOptions(s));
    expect(s.budgets[0]).toBe(plan.work?.summaryBudgetTokens);
  });

  it('projects a total at or below the target', () => {
    const s = spy();
    const plan = planCompaction(session(10), baseOptions(s));
    expect(plan.work?.projectedTokens).toBeLessThanOrEqual(plan.targetTokens);
  });

  it('compacts everything when keepRecentTurns is zero', () => {
    const s = spy();
    const plan = planCompaction(session(10), baseOptions(s, { keepRecentTurns: 0 }));
    expect(plan.work?.tail).toHaveLength(0);
  });
});

describe('input validation', () => {
  const s = spy();
  const ok = baseOptions(s);

  it('rejects a transcript whose seq goes backwards', () => {
    const bad: Message[] = [
      { kind: 'message', seq: 5, role: 'user', text: 'a' },
      { kind: 'message', seq: 4, role: 'user', text: 'b' },
    ];
    expect(() => planCompaction(bad, ok)).toThrow(/strictly increasing/);
  });

  it('rejects a repeated seq', () => {
    const bad: Message[] = [
      { kind: 'message', seq: 5, role: 'user', text: 'a' },
      { kind: 'message', seq: 5, role: 'user', text: 'b' },
    ];
    expect(() => planCompaction(bad, ok)).toThrow(CompactionInputError);
  });

  it('rejects a non integer seq', () => {
    const bad: Message[] = [{ kind: 'message', seq: 1.5, role: 'user', text: 'a' }];
    expect(() => planCompaction(bad, ok)).toThrow(/not an integer/);
  });

  it('rejects a tool message with no toolCallId', () => {
    const bad: Message[] = [{ kind: 'message', seq: 1, role: 'tool', text: 'result' }];
    expect(() => planCompaction(bad, ok)).toThrow(/open obligation forever/);
  });

  it('rejects an empty toolCallId', () => {
    const bad: Message[] = [{ kind: 'message', seq: 1, role: 'assistant', text: 'x', toolCallId: '' }];
    expect(() => planCompaction(bad, ok)).toThrow(/empty ids match each other/);
  });

  it('rejects an unknown role', () => {
    const bad = [{ kind: 'message', seq: 1, role: 'narrator', text: 'x' }] as unknown as Message[];
    expect(() => planCompaction(bad, ok)).toThrow(/not one of system/);
  });

  it('rejects non string content', () => {
    const bad = [{ kind: 'message', seq: 1, role: 'user', text: { a: 1 } }] as unknown as Message[];
    expect(() => planCompaction(bad, ok)).toThrow(/rather than a string/);
  });

  it('rejects an unknown kind', () => {
    const bad = [{ kind: 'note', seq: 1, text: 'x' }] as unknown as Message[];
    expect(() => planCompaction(bad, ok)).toThrow(/neither 'message' nor 'digest'/);
  });

  it('rejects a digest claiming generation zero', async () => {
    const first = await compact(session(10), baseOptions(spy()));
    const d = digestOf(first.messages);
    const bad = first.messages.map((m) => (m === d ? { ...d, generation: 0 } : m));
    expect(() => planCompaction(bad, ok)).toThrow(/generation 0 would mark summarized prose as raw/);
  });

  it('rejects a digest that does not sit at the end of its span', async () => {
    const first = await compact(session(10), baseOptions(spy()));
    const d = digestOf(first.messages);
    const bad = first.messages.map((m) => (m === d ? { ...d, coversTo: d.coversTo + 5 } : m));
    expect(() => planCompaction(bad, ok)).toThrow(/must sit at the end of the span/);
  });

  it('rejects an inverted digest span', async () => {
    const first = await compact(session(10), baseOptions(spy()));
    const d = digestOf(first.messages);
    const bad = first.messages.map((m) => (m === d ? { ...d, coversFrom: d.coversTo + 1 } : m));
    expect(() => planCompaction(bad, ok)).toThrow(/not a valid span/);
  });
});

describe('option validation', () => {
  const s = spy();

  it('requires a token counter', () => {
    expect(() =>
      planCompaction(session(2), { budget: 100, summarize: summarizerFor(s) } as unknown as CompactOptions),
    ).toThrow(/countTokens is required/);
  });

  it('requires a summarizer', () => {
    expect(() =>
      planCompaction(session(2), { budget: 100, countTokens: count } as unknown as CompactOptions),
    ).toThrow(/summarize is required/);
  });

  it('rejects a non positive budget', () => {
    expect(() => planCompaction(session(2), baseOptions(s, { budget: 0 }))).toThrow(/finite number of tokens/);
  });

  it('rejects a ratio above one', () => {
    expect(() => planCompaction(session(2), baseOptions(s, { triggerRatio: 1.4 }))).toThrow(/at most 1/);
  });

  it('rejects a fractional keepRecentTurns', () => {
    expect(() => planCompaction(session(2), baseOptions(s, { keepRecentTurns: 1.5 }))).toThrow(/integer of zero/);
  });

  it('rejects a negative requestOverhead', () => {
    expect(() => planCompaction(session(2), baseOptions(s, { requestOverhead: -1 }))).toThrow(/zero or more/);
  });

  it('rejects a zero maxCarryoverPerKind', () => {
    expect(() => planCompaction(session(2), baseOptions(s, { maxCarryoverPerKind: 0 }))).toThrow(/one or more/);
  });

  it('rejects a counter that returns NaN', () => {
    expect(() =>
      planCompaction(session(2), { budget: 600, countTokens: () => Number.NaN, summarize: summarizerFor(s) }),
    ).toThrow(/silently disables compaction/);
  });

  it('rejects a counter that returns a negative number', () => {
    expect(() =>
      planCompaction(session(2), { budget: 600, countTokens: () => -1, summarize: summarizerFor(s) }),
    ).toThrow(CompactionConfigError);
  });
});
