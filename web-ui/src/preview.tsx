import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { CodeBlock } from './components/CodeBlock';
import { ExecutionDetailDropdown } from './components/ExecutionDetailDropdown';
import { ImageViewer } from './components/ImageViewer';
import { ThinkingSection } from './components/ThinkingSection';
import type { ExecutionStepStatus } from './types/messages';
import './index.css';

type Attempt = {
  attemptId: string; batchId: string; trialId: string; seed?: number | null; profile: string;
  robot: string; task: string; model: string; state: string; active?: boolean;
  startedAt?: string | null; endedAt?: string | null; elapsedMs?: number | null;
  statusDetail?: string; legacyAliases?: string[]; batchLabel?: string; source?: string;
  failure?: {exitCode?: number; errorType?: string; source?: string};
};

const group = (items: Attempt[]) => {
  const batches = new Map<string, Attempt[]>();
  for (const attempt of items) {
    const rows = batches.get(attempt.batchId) ?? [];
    rows.push(attempt);
    batches.set(attempt.batchId, rows);
  }
  return batches;
};

type ModelData = { request_id: string; model: string; role?: string };
type EventPayloads = {
  'attempt.state': {state: string};
  'model.request': ModelData & {body: unknown};
  'model.delta': ModelData & {content?: string; reasoning?: string};
  'model.response': ModelData & {body: unknown; status?: string};
  'execution.started': {block_id: string; code: string};
  'execution.finished': {block_id: string; stdout?: string; stderr?: string; sandbox_rc?: number; error_type?: string};
  'tool.step': {
    block_id: string; tool_name: string; step_index: number; step_id?: string;
    status?: ExecutionStepStatus; details?: Record<string, unknown>; highlight?: boolean;
    text: string; images: string[];
  };
  'log.message': {text: string};
  'camera.frame': {sourceId: string; asset: string};
  'media.ready': {sourceId: string; asset: string; mediaType: 'video'};
  'metrics.recorded': {metrics: {key: string; value: string | number | boolean | null; unit?: string}[]};
};
type WebEvent = {[K in keyof EventPayloads]: {
  version: 1; attemptId: string; batchId: string; trialId: string;
  seq: number; timestamp: string | null; elapsedMs: number | null; kind: K; data: EventPayloads[K];
}}[keyof EventPayloads];
type EventPage = {events: WebEvent[]; next: number};
const eventsURL = (id: string) => '/api/attempts/' + encodeURIComponent(id) + '/events';
const mediaURL = (id: string, asset: string) =>
  '/media/' + encodeURIComponent(id) + '/' + asset.split('/').map(encodeURIComponent).join('/');
const time = (ms: number) => (ms / 1000).toFixed(1) + ' s';
const stateLabel = (state: string) => state.replace(/_/g, ' ');
const terminalStates = new Set(['complete', 'error', 'interrupted', 'not_started', 'cancelled', 'replaced']);
function attemptTime(attempt: Attempt, now: number) {
  if (typeof attempt.elapsedMs === 'number' && Number.isFinite(attempt.elapsedMs)) return time(attempt.elapsedMs);
  const start = attempt.startedAt ? Date.parse(attempt.startedAt) : NaN;
  if (attempt.active && attempt.state === 'running' && Number.isFinite(start)) return time(Math.max(0, now - start));
  return 'Unknown elapsed time';
}
const panel = 'rounded-lg border border-surface-border bg-surface-raised p-3';
const rawText = 'whitespace-pre-wrap break-words text-sm font-mono';
async function get<T>(url: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(url, {cache: 'no-store', signal});
  if (!response.ok) throw new Error('HTTP ' + response.status);
  return response.json();
}

function Raw({label, body}: {label: string; body: unknown}) {
  const [open, setOpen] = useState(false);
  return <details onToggle={e => setOpen(e.currentTarget.open)}>
    <summary className="cursor-pointer text-accent">{label}</summary>
    {open && <pre className={rawText}>{typeof body === 'string' ? body : JSON.stringify(body, null, 2)}</pre>}
  </details>;
}

function object(value: unknown): Record<string, unknown> {
  return value !== null && typeof value === 'object' ? value as Record<string, unknown> : {};
}

function requestImages(body: unknown): string[] {
  const request = object(body);
  const messages = request.messages ?? request.input;
  if (!Array.isArray(messages)) return [];
  return messages.flatMap(message => {
    const content = object(message).content;
    if (!Array.isArray(content)) return [];
    return content.flatMap(part => {
      const image = object(part).image_url;
      const src = typeof image === 'string' ? image : object(image).url;
      return typeof src === 'string' && /^data:image\/(jpeg|png|webp);base64,/i.test(src) ? [src] : [];
    });
  });
}

function replyText(body: unknown) {
  const value = object(body);
  const first = Array.isArray(value.choices) ? object(value.choices[0]) : {};
  const message = object(first.message);
  const text = message.content ?? value.output_text;
  const reasoning = message.reasoning ?? message.reasoning_content;
  return {text: typeof text === 'string' ? text : '', reasoning: typeof reasoning === 'string' ? reasoning : ''};
}

function Monitor() {
  const [attempts, setAttempts] = useState<Attempt[]>([]);
  const [listError, setListError] = useState('');
  const [find, setFind] = useState('');
  const [scope, setScope] = useState<'all' | 'current' | 'history'>('all');
  const [link] = useState(() => new URLSearchParams(location.search));
  const [selected, select] = useState(link.get('attempt') ?? '');
  const [split, setSplit] = useState(58);
  const main = useRef<HTMLElement>(null);
  const [now, setNow] = useState(Date.now);
  const visible = attempts.filter(a => (scope === 'all' || (scope === 'current') === (a.active === true))
    && [a.attemptId, a.batchLabel, a.task, a.model, a.profile, stateLabel(a.state)].join(' ').toLowerCase().includes(find.toLowerCase()));
  const current = visible.find(a => a.attemptId === selected);
  const batches = group(visible);
  function choose(id: string) {
    select(id);
    const url = new URL(location.href);
    url.searchParams.set('attempt', id);
    url.searchParams.delete('run');
    history.replaceState(null, '', url);
  }
  useEffect(() => {
    const abort = new AbortController();
    let timer: number;
    async function refresh() {
      try {
        const rows = await get<Attempt[]>('/api/attempts', abort.signal);
        if (!abort.signal.aborted) {setAttempts(rows); setListError('');}
      } catch {
        if (!abort.signal.aborted) setListError('Experiment list disconnected. Retrying…');
      } finally {
        if (!abort.signal.aborted) timer = window.setTimeout(refresh, 1500);
      }
    }
    refresh();
    const tick = setInterval(() => setNow(Date.now()), 250);
    return () => {abort.abort(); clearInterval(tick); clearTimeout(timer);};
  }, []);
  useEffect(() => {
    if (visible.some(a => a.attemptId === selected)) return;
    const legacy = selected || link.get('run');
    const aliases = legacy ? visible.filter(a => a.legacyAliases?.includes(legacy)) : [];
    const matching = aliases.find(a => a.source === 'current') ?? aliases[0];
    if (matching) choose(matching.attemptId);
    else if (visible[0] && (!selected || attempts.length)) choose(visible[0].attemptId);
  }, [visible, selected, attempts.length, link]);
  return <div className="flex h-full flex-col text-text-primary">
    <header className="flex flex-wrap items-center gap-4 border-b border-surface-border px-5 py-3">
      <img src="/capx_logo.svg" alt="" className="h-7 w-7"/>
      <h1 className="text-lg font-bold">CaP-X Experiment Monitor</h1>
      <span className="rounded bg-accent/10 px-2 text-sm text-accent">Preview</span>
      {current && <span aria-label="Attempt elapsed" className="ml-auto font-mono">
        {stateLabel(current.state)} · {attemptTime(current, now)}
      </span>}
    </header>
    <div className="flex flex-wrap gap-2 border-b border-surface-border px-5 py-3">
      <select aria-label="Experiment scope" className="rounded bg-surface-raised px-2"
        value={scope} onChange={e => setScope(e.target.value as typeof scope)}>
        <option value="all">All experiments</option><option value="current">Current evaluation</option><option value="history">History</option>
      </select>
      <input aria-label="Search experiments" className="rounded bg-surface-raised px-2" placeholder="Search experiments"
        value={find} onChange={e => setFind(e.target.value)}/>
      <select aria-label="Experiment attempt" className="min-w-0 max-w-full rounded bg-surface-raised px-2"
        value={visible.some(a => a.attemptId === selected) ? selected : ''} onChange={e => choose(e.target.value)}>
        <option value="" disabled>Select an attempt</option>
        {[...batches].map(([batch, rows]) => <optgroup key={batch} label={rows[0].batchLabel ?? batch}>
          {rows.map(a => <option key={a.attemptId} value={a.attemptId}>
            {a.task} · {a.profile}{a.seed == null ? '' : ' · seed ' + a.seed} · {a.attemptId.split(':').at(-1)}
          </option>)}
        </optgroup>)}
      </select>
      {listError && <span role="alert">{listError}</span>}
    </div>
    <main ref={main} className="flex min-h-0 flex-1">
      {current ? <>
        <AttemptView key={current.attemptId} attempt={current} split={split} onSplit={setSplit} width={main}/>
      </> : <p className="p-5 text-text-secondary">{attempts.length ? 'Select an attempt.' : 'No attempts recorded.'}</p>}
    </main>
  </div>;
}

function AttemptView({attempt, split, onSplit, width}: {
  attempt: Attempt; split: number; onSplit: (value: number) => void; width: React.RefObject<HTMLElement>;
}) {
  const [events, setEvents] = useState<WebEvent[]>([]);
  const [error, setError] = useState('');
  const [showVideo, setShowVideo] = useState(false);
  const [showLogs, setShowLogs] = useState(false);
  const [failure, setFailure] = useState<Attempt['failure']>();
  const [eventsLoaded, setEventsLoaded] = useState(false);
  const id = attempt.attemptId;
  const attachments = mediaURL(id, 'attachments/');
  const dragging = useRef(false);
  const terminal = terminalStates.has(attempt.state);
  const liveEvents = !terminal && attempt.active === true;
  const failed = attempt.state === 'error';
  useEffect(() => {
    if (!failed) return;
    const abort = new AbortController();
    get<Attempt>('/api/attempts/' + encodeURIComponent(id), abort.signal)
      .then(row => {if (!abort.signal.aborted) setFailure(row.failure);})
      .catch(() => {});
    return () => abort.abort();
  }, [id, failed]);
  useEffect(() => {
    const abort = new AbortController();
    let next = -1;
    let timer: number;
    async function poll() {
      let again = true, delay = 400;
      try {
        const page = await get<EventPage>(eventsURL(id) + '?after=' + next, abort.signal);
        if (abort.signal.aborted) return;
        const feed = page.events.filter(e => e.version === 1 && e.attemptId === id && e.seq > next);
        next = page.next;
        if (feed.length) setEvents(previous => {
          const last = previous.at(-1)?.seq ?? -1;
          return [...previous, ...feed.filter(e => e.seq > last)];
        });
        setError('');
        again = page.events.length === 100 || liveEvents;
        if (page.events.length < 100) setEventsLoaded(true);
        if (page.events.length === 100) delay = 0;
      } catch {
        if (!abort.signal.aborted) setError('Event stream disconnected. Retrying…');
        delay = 1500;
      } finally {
        if (!abort.signal.aborted && again) timer = window.setTimeout(poll, delay);
      }
    }
    poll();
    return () => {abort.abort(); clearTimeout(timer);};
  }, [id, liveEvents, terminal]);
  const {visible, streams, tools, outputs, frame, video} = useMemo(() => {
    const visible: WebEvent[] = [], streams = new Map<string, {content: string; reasoning: string; complete: boolean}>();
    const tools = new Map<string, Map<string | number, EventPayloads['tool.step']>>();
    const outputs = new Map<string, EventPayloads['execution.finished']>();
    let frame: Extract<WebEvent, {kind: 'camera.frame'}> | undefined, video: string | undefined;
    for (const e of events) {
      if (e.kind === 'model.delta' || e.kind === 'model.response') {
        const key = e.data.request_id;
        const item = streams.get(key) ?? {content: '', reasoning: '', complete: false};
        if (e.kind === 'model.delta') {
          item.content += e.data.content ?? ''; item.reasoning += e.data.reasoning ?? '';
        } else {item.complete = true; visible.push(e);}
        streams.set(key, item);
      } else if (e.kind === 'tool.step') {
        const key = e.data.block_id;
        const steps = tools.get(key) ?? new Map();
        steps.set(e.data.step_id ?? e.data.step_index, e.data);
        tools.set(key, steps);
      } else if (e.kind === 'execution.finished') outputs.set(e.data.block_id, e.data);
      else if (e.kind === 'camera.frame') frame = e;
      else if (e.kind === 'media.ready') video = e.data.asset;
      else visible.push(e);
    }
    return {visible, streams, tools, outputs, frame, video};
  }, [events]);
  const setClamped = (value: number) => onSplit(Math.min(75, Math.max(25, value)));
  const displayVideo = video && (showVideo || !frame);
  return <>
    <section aria-label="Event timeline" style={{width: split + '%'}} className="min-w-0 overflow-y-auto p-4">
      <p className="mb-2 text-text-secondary">{attempt.task} · {attempt.robot} · {attempt.model}</p>
      <label className="mb-3 block"><input type="checkbox" checked={showLogs} onChange={e => setShowLogs(e.target.checked)}/> Raw simulator logs</label>
      {error && <p role="alert">{error}</p>}
      {(failed || attempt.statusDetail || attempt.endedAt) && <div role="status" className={panel + ' mb-3'}>
        {failed && <p className="font-semibold">Attempt failed</p>}
        {attempt.statusDetail && <p>{attempt.statusDetail}</p>}
        {attempt.endedAt && Number.isFinite(Date.parse(attempt.endedAt)) && <p>
          Ended <time dateTime={attempt.endedAt}>{new Date(attempt.endedAt).toLocaleString()}</time>
        </p>}
        {failure?.exitCode !== undefined && <p>Process exit code: {failure.exitCode}</p>}
        {failure?.errorType && <p className={rawText}>{failure.errorType} ({failure.source})</p>}
        {failure && failure.exitCode === undefined && !failure.errorType && !attempt.statusDetail && <p>No diagnostic was recorded.</p>}
      </div>}
      <div className="space-y-3">{visible.map(e => {
        if (e.kind === 'log.message' && !showLogs) return null;
        const delta = e.kind === 'model.request' ? streams.get(e.data.request_id) : undefined;
        const block = e.kind === 'execution.started' ? e.data.block_id : '';
        const output = outputs.get(block);
        const reply = e.kind === 'model.response' ? replyText(e.data.body) : null;
        return <article key={e.seq} className={panel}>
          <div className="mb-2 flex justify-between gap-2 text-xs text-text-tertiary">
            <strong>{e.kind}</strong>{typeof e.elapsedMs === 'number' && <span>{time(e.elapsedMs)}</span>}
          </div>
          {e.kind === 'attempt.state' && <p>{stateLabel(e.data.state)}</p>}
          {e.kind === 'model.request' && <>
            <p>{e.data.model}{e.data.role && ' · ' + e.data.role}</p><Raw label="Raw request" body={e.data.body}/>
            <div className="flex flex-wrap gap-2">{requestImages(e.data.body).map((image, i) =>
              <ImageViewer key={i} src={image} className="max-h-24 w-auto cursor-pointer" alt={'Request image ' + (i + 1)}/>
            )}</div>
            {delta && !delta.complete && <>
              {delta.reasoning && <ThinkingSection content={delta.reasoning}/>}
              <pre className={rawText}>{delta.content}</pre>
            </>}
          </>}
          {e.kind === 'model.response' && <>
            <p>{e.data.model}{e.data.status != null && ' · ' + e.data.status}</p><Raw label="Raw response" body={e.data.body}/>
            {(reply?.reasoning || streams.get(e.data.request_id)?.reasoning) &&
              <ThinkingSection content={reply?.reasoning || streams.get(e.data.request_id)!.reasoning}/>}
            {(reply?.text || streams.get(e.data.request_id)?.content) &&
              <pre className={rawText}>{reply?.text || streams.get(e.data.request_id)?.content}</pre>}
          </>}
          {e.kind === 'execution.started' && <>
            <CodeBlock code={e.data.code} collapsible/>
            {output && <Raw label="Execution output" body={output}/>}
            <ExecutionDetailDropdown raw blockIndex={Number(block) - 1} isExecuting={!output && attempt.active && attempt.state === 'running'}
              steps={[...(tools.get(block)?.values() ?? [])].map(s => ({
                toolName: s.tool_name, stepIndex: s.step_index, stepId: s.step_id, text: s.text,
                highlight: s.highlight, status: s.status, details: s.details,
                images: (s.images ?? []).filter(image =>
                  image.startsWith(attachments) && /^[a-f0-9]{64}\.(jpg|png)$/.test(image.slice(attachments.length))
                ),
              }))}/>
          </>}
          {e.kind === 'log.message' && <pre className={rawText}>{e.data.text}</pre>}
          {e.kind === 'metrics.recorded' && <dl>{e.data.metrics.map(m => <div key={m.key} className="flex justify-between">
            <dt>{m.key}</dt><dd>{m.value === null ? '—' : String(m.value)}{m.unit ? ' ' + m.unit : ''}</dd>
          </div>)}</dl>}
        </article>;
      })}</div>
    </section>
    <div role="separator" aria-orientation="vertical" aria-label="Resize panels" aria-valuenow={split}
      aria-valuemin={25} aria-valuemax={75} tabIndex={0}
      className="w-2 shrink-0 touch-none cursor-col-resize bg-surface-border hover:bg-accent/40"
      onKeyDown={e => {
        if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {e.preventDefault(); setClamped(split + (e.key === 'ArrowRight' ? 2 : -2));}
      }}
      onPointerDown={e => {dragging.current = true; e.currentTarget.setPointerCapture(e.pointerId);}}
      onLostPointerCapture={() => {dragging.current = false;}}
      onPointerMove={e => {
        const rect = width.current?.getBoundingClientRect();
        if (dragging.current && rect?.width) setClamped((e.clientX - rect.left) / rect.width * 100);
      }}
    />
    <aside aria-label="Camera and recording" className="min-w-0 flex-1 overflow-y-auto p-4">
      <h2 className="mb-3 font-semibold">Camera and recording</h2>
      {video && frame && <button className="mb-3 text-accent" onClick={() => setShowVideo(v => !v)}>{displayVideo ? 'Latest frame' : 'Play recording'}</button>}
      {displayVideo ? <video className="w-full" controls src={mediaURL(id, video!)}/>
        : frame ? <ImageViewer src={mediaURL(id, frame.data.asset) + '?rev=' + frame.seq} alt="Simulation camera"/>
        : !liveEvents ? <p>{eventsLoaded ? 'No camera frames or recording are available.' : 'Loading saved media…'}</p>
        : <p>Waiting for a camera frame.</p>}
    </aside>
  </>;
}

createRoot(document.getElementById('root')!).render(<Monitor/>);
