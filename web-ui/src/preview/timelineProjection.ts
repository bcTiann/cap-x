import type { EvaluationPhase, EventOf, WebEvent } from './events';

type Source = {id: string; label: string};
type ModelEvent = EventOf<'model.request' | 'model.delta' | 'model.response'>;
type ExecutionEvent = EventOf<'execution.started' | 'execution.finished' | 'tool.step'>;
type AuxiliaryEvent = EventOf<'round.phase' | 'attempt.state' | 'log.message' | 'observation.frame'>;

type EntryBase = {
  key: string; firstSeq: number; lastSeq: number; elapsedMs: number | null;
  source: Source; round?: number; phase?: EvaluationPhase;
};

export type ModelEntry = EntryBase & {
  kind: 'model'; requestId?: string; model?: string; purpose?: string;
  request?: EventOf<'model.request'>; response?: EventOf<'model.response'>;
  content: string; reasoning: string;
};
export type ExecutionEntry = EntryBase & {
  kind: 'execution'; blockId?: string; start?: EventOf<'execution.started'>;
  finish?: EventOf<'execution.finished'>; tools: Map<string, EventOf<'tool.step'>>;
};
type AuxiliaryEntry = EntryBase & {kind: 'phase' | 'status' | 'log' | 'observation'; event: AuxiliaryEvent};
export type TimelineEntry = ModelEntry | ExecutionEntry | AuxiliaryEntry;
export type TimelineGroup = {key: string; round?: number; phase?: EvaluationPhase; entries: TimelineEntry[]};

const simulation: Source = {id: 'simulation', label: 'Simulation'};
const evaluation: Source = {id: 'evaluation', label: 'Evaluation'};
const phaseLabels: Record<EvaluationPhase, string> = {
  initial_observation: 'Initial observation',
  coding: 'Code generation',
  execution: 'Code execution',
  visual_feedback: 'Visual feedback',
  preflight: 'Preflight',
};

export function phaseLabel(phase?: EvaluationPhase) {
  return phase && Object.hasOwn(phaseLabels, phase) ? phaseLabels[phase] : undefined;
}

export function purposeLabel(purpose?: string) {
  if (purpose === 'coding') return 'Code generation';
  if (purpose === 'visual_differencing') return 'Visual comparison';
  if (purpose === 'vision_probe') return 'Vision check';
  return purpose;
}

export function object(value: unknown): Record<string, unknown> {
  return value !== null && typeof value === 'object' ? value as Record<string, unknown> : {};
}

function nonempty(value: unknown) {
  return typeof value === 'string' ? value.trim() || undefined : undefined;
}

function usable(value: unknown) {
  const label = nonempty(value);
  return label?.toLowerCase() === 'model' ? undefined : label;
}

function sourceFor(name?: string): Source {
  const lower = name?.toLowerCase();
  if (lower === 'sim' || lower === 'simulation') return simulation;
  if (lower && /(^|[/-])qwen(?:$|[-./_]|[0-9])/.test(lower)) return {id: 'qwen', label: 'Qwen'};
  if (lower && /(^|[/-])codex(?:$|[-./_]|[0-9])/.test(lower)) return {id: 'codex', label: 'Codex'};
  if (lower === 'openai') return {id: 'openai', label: 'OpenAI'};
  if (lower === 'anthropic') return {id: 'anthropic', label: 'Anthropic'};
  if (lower === 'google') return {id: 'google', label: 'Google'};
  return name && lower ? {id: lower, label: name} : {id: 'unknown', label: 'Unknown source'};
}

function recordedModel(event: ModelEvent) {
  const data = event.data;
  const body = 'body' in data ? object(data.body) : {};
  return usable(data.model_id) ?? usable(body.model);
}

function modelSource(event: ModelEvent, model?: string) {
  return sourceFor(usable(event.data.provider) ?? model ?? usable(event.data.model));
}

function explicitRound(event: WebEvent) {
  const round = event.data.round;
  return typeof round === 'number' && Number.isInteger(round) && round > 0 ? round : undefined;
}

function base(event: WebEvent, key: string, source: Source): EntryBase {
  return {
    key, source, firstSeq: event.seq, lastSeq: event.seq, elapsedMs: event.elapsedMs,
    round: explicitRound(event), phase: phaseLabel(event.data.phase) ? event.data.phase : undefined,
  };
}

function update(entry: EntryBase, event: WebEvent) {
  entry.lastSeq = event.seq;
  if (entry.round === undefined) entry.round = explicitRound(event);
  if (entry.phase === undefined && phaseLabel(event.data.phase)) entry.phase = event.data.phase;
}

function modelEvent(event: ModelEvent, entries: TimelineEntry[], requests: Map<string, ModelEntry>) {
  const id = nonempty(event.data.request_id);
  const key = id ? 'id:' + id : 'sequence:' + event.seq;
  const model = recordedModel(event);
  const source = modelSource(event, model);
  let entry = requests.get(key);
  if (!entry) {
    entry = {...base(event, 'request:' + key, source), kind: 'model', requestId: id, content: '', reasoning: ''};
    requests.set(key, entry);
    entries.push(entry);
  }
  update(entry, event);
  if (source.id !== 'unknown' && (event.kind === 'model.request' || entry.source.id === 'unknown'
    || usable(event.data.provider))) entry.source = source;
  entry.model = model ?? entry.model ?? usable(event.data.model);
  entry.purpose ??= event.data.purpose ?? event.data.role;
  switch (event.kind) {
    case 'model.request':
      entry.request ??= event;
      break;
    case 'model.delta':
      entry.content += event.data.content ?? '';
      entry.reasoning += event.data.reasoning ?? '';
      break;
    case 'model.response':
      entry.response = event;
      break;
  }
}

function executionEvent(event: ExecutionEvent, entries: TimelineEntry[], blocks: Map<string, ExecutionEntry>) {
  const id = event.data.block_id == null ? undefined : String(event.data.block_id).trim() || undefined;
  const key = id ? 'id:' + id : 'sequence:' + event.seq;
  let entry = blocks.get(key);
  if (!entry) {
    entry = {...base(event, 'block:' + key, simulation), kind: 'execution', blockId: id, tools: new Map()};
    blocks.set(key, entry);
    entries.push(entry);
  }
  update(entry, event);
  if (event.kind === 'execution.started') entry.start ??= event;
  else if (event.kind === 'execution.finished') entry.finish = event;
  else entry.tools.set(event.data.step_id ? 'id:' + event.data.step_id : 'index:' + event.data.step_index, event);
}

function timelineGroups(entries: TimelineEntry[]) {
  const groups: TimelineGroup[] = [];
  for (const entry of entries) {
    const {round, phase} = entry;
    const last = groups.at(-1);
    if (last && last.round === round && (round !== undefined || last.phase === phase)) last.entries.push(entry);
    else groups.push({key: entry.key, round, phase: round === undefined ? phase : undefined, entries: [entry]});
  }
  return groups;
}

/** Use persisted sequence order and explicit metadata, including for partial legacy records. */
export function projectTimeline(events: readonly WebEvent[], source = 'all', through = Infinity, includeLogs = true) {
  const requests = new Map<string, ModelEntry>();
  const blocks = new Map<string, ExecutionEntry>();
  const entries: TimelineEntry[] = [];
  const ordered = events.every((event, index) => index === 0 || events[index - 1].seq <= event.seq)
    ? events : [...events].sort((a, b) => a.seq - b.seq);
  let lastSeq = -1;
  for (const event of ordered) {
    if (event.seq > through) break;
    if (event.seq === lastSeq) continue;
    lastSeq = event.seq;
    switch (event.kind) {
      case 'model.request':
      case 'model.delta':
      case 'model.response':
        modelEvent(event, entries, requests);
        break;
      case 'execution.started':
      case 'execution.finished':
      case 'tool.step':
        executionEvent(event, entries, blocks);
        break;
      case 'round.phase':
        entries.push({...base(event, 'phase:' + event.seq, simulation), kind: 'phase', event});
        break;
      case 'observation.frame':
        entries.push({...base(event, 'observation:' + event.seq, simulation), kind: 'observation', event});
        break;
      case 'attempt.state':
        entries.push({...base(event, 'status:' + event.seq, evaluation), kind: 'status', event});
        break;
      case 'log.message':
        entries.push({...base(event, 'log:' + event.seq,
          sourceFor(usable(event.data.provider) ?? usable(event.data.model) ?? 'simulation')), kind: 'log', event});
        break;
    }
  }
  const sources = [...new Map(entries.map(entry => [entry.source.id, entry.source])).values()];
  const visible = entries.filter(entry => (source === 'all' || entry.source.id === source)
    && (includeLogs || entry.kind !== 'log'));
  return {
    groups: timelineGroups(visible),
    sources,
    lastSeq,
    latest: visible.reduce((highest, entry) => Math.max(highest, entry.lastSeq), -1),
  };
}

function text(value: unknown): string | undefined {
  if (typeof value === 'string') return value;
  if (Array.isArray(value)) {
    const parts = value.map(item => object(item).text).filter(item => typeof item === 'string');
    if (parts.length) return parts.join('');
  }
  return undefined;
}

export function replyText(body: unknown) {
  const value = object(body);
  const choice = Array.isArray(value.choices) ? object(value.choices[0]) : {};
  const message = object(choice.message);
  const responses = Array.isArray(value.output) ? value.output.flatMap(item => {
    const content = object(item).content;
    return Array.isArray(content) ? content : [];
  }) : undefined;
  return {
    content: text(message.content) ?? text(value.output_text) ?? text(responses)
      ?? (typeof body === 'string' ? body : undefined),
    reasoning: text(message.reasoning) ?? text(message.reasoning_content),
  };
}
