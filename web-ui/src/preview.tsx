import { useEffect, useMemo, useRef, useState } from 'react';
import type { CSSProperties } from 'react';
import { createRoot } from 'react-dom/client';
import { AttemptMedia } from './preview/AttemptMedia';
import type { MediaFrame, MediaVideo } from './preview/AttemptMedia';
import { AttemptSelector } from './preview/AttemptSelector';
import { getJson, isTerminal, resolveAttempt, stateLabel, visibleAttempts } from './preview/attempts';
import type { Attempt, AttemptScope } from './preview/attempts';
import type { Metric } from './preview/events';
import { ResultSummary } from './preview/ResultSummary';
import { Timeline } from './preview/Timeline';
import { useAttemptEvents } from './preview/useAttemptEvents';
import './index.css';
import './preview/layout.css';

function attemptTime(attempt: Attempt, now: number) {
  if (typeof attempt.elapsedMs === 'number' && Number.isFinite(attempt.elapsedMs)) {
    return (attempt.elapsedMs / 1000).toFixed(1) + ' s';
  }
  const start = attempt.startedAt ? Date.parse(attempt.startedAt) : NaN;
  if (attempt.active && attempt.state === 'running' && Number.isFinite(start)) {
    return (Math.max(0, now - start) / 1000).toFixed(1) + ' s';
  }
  return '';
}

function Monitor() {
  const [attempts, setAttempts] = useState<Attempt[]>([]);
  const [listError, setListError] = useState('');
  const [search, setSearch] = useState('');
  const [scope, setScope] = useState<AttemptScope>('all');
  const [link] = useState(() => new URLSearchParams(location.search));
  const [selection, setSelection] = useState(link.get('attempt') ?? '');
  const [split, setSplit] = useState(58);
  const visible = useMemo(() => visibleAttempts(attempts, scope, search), [attempts, scope, search]);
  const selectedId = resolveAttempt(visible, selection, link.get('run'));
  const current = visible.find(attempt => attempt.attemptId === selectedId);

  useEffect(() => {
    const controller = new AbortController();
    let timer: number;
    async function refresh() {
      try {
        const rows = await getJson<Attempt[]>('/api/attempts', controller.signal);
        if (!controller.signal.aborted) {
          setAttempts(rows);
          setListError('');
        }
      } catch {
        if (!controller.signal.aborted) setListError('实验列表暂时断开，正在重试。');
      } finally {
        if (!controller.signal.aborted) timer = window.setTimeout(refresh, 1500);
      }
    }
    refresh();
    return () => {controller.abort(); clearTimeout(timer);};
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    setSelection(selectedId);
    const url = new URL(location.href);
    url.searchParams.set('attempt', selectedId);
    url.searchParams.delete('run');
    if (url.href !== location.href) history.replaceState(null, '', url);
  }, [selectedId]);

  return <div className="flex h-full min-h-0 flex-col text-text-primary">
    <header className="flex items-center gap-2.5 border-b border-surface-border px-3 py-2.5 md:px-5">
      <img src="/capx_logo.svg" alt="" className="h-6 w-6"/>
      <h1 className="font-bold md:text-lg">CaP-X 实验看板</h1>
    </header>
    <AttemptSelector attempts={visible} selected={selectedId ?? ''} scope={scope} search={search} error={listError}
      onScope={setScope} onSearch={setSearch} onChoose={setSelection}/>
    {current
      ? <AttemptView key={current.attemptId} attempt={current} split={split} onSplit={setSplit}/>
      : <main className="p-5 text-text-secondary">{attempts.length ? '筛选条件下没有试次。' : '暂无试次记录。'}</main>}
  </div>;
}

function AttemptView({attempt, split, onSplit}: {attempt: Attempt; split: number; onSplit: (value: number) => void}) {
  const [now, setNow] = useState(Date.now);
  const [failure, setFailure] = useState<Attempt['failure']>();
  const layout = useRef<HTMLElement>(null);
  const dragging = useRef(false);
  const id = attempt.attemptId;
  const terminal = isTerminal(attempt);
  const live = !terminal && attempt.active === true;
  const failed = attempt.state === 'error';
  const running = live && attempt.state === 'running';
  const {events, error, eventsLoaded} = useAttemptEvents(id, live, terminal);

  useEffect(() => {
    if (!running) return;
    setNow(Date.now());
    const timer = window.setInterval(() => setNow(Date.now()), 250);
    return () => clearInterval(timer);
  }, [running]);

  useEffect(() => {
    if (!failed) return;
    const controller = new AbortController();
    getJson<Attempt>('/api/attempts/' + encodeURIComponent(id), controller.signal)
      .then(row => {if (!controller.signal.aborted) setFailure(row.failure);})
      .catch(() => {});
    return () => controller.abort();
  }, [failed, id]);

  const {frames, videos, metrics} = useMemo(() => {
    const frames: MediaFrame[] = [];
    const videos: MediaVideo[] = [];
    let metrics: Metric[] = [];
    for (const event of events) {
      if (event.kind === 'camera.frame') frames.push({
        seq: event.seq, asset: event.data.asset, snapshot: event.data.snapshotAsset,
        sourceId: event.data.sourceId, round: event.data.round, live: true,
      });
      else if (event.kind === 'observation.frame') frames.push({
        seq: event.seq, asset: event.data.asset, snapshot: event.data.asset, label: event.data.label,
        sourceId: event.data.sourceId, round: event.data.round ?? event.data.turn, live: false,
      });
      else if (event.kind === 'media.ready') videos.push({
        seq: event.seq, asset: event.data.asset, turn: event.data.turn, sourceId: event.data.sourceId,
      });
      else if (event.kind === 'metrics.recorded') metrics = event.data.metrics;
    }
    return {frames, videos, metrics};
  }, [events]);

  const duration = attemptTime(attempt, now);
  const setClamped = (value: number) => onSplit(Math.min(75, Math.max(25, value)));
  return <>
    <div aria-label="Attempt elapsed" className="border-b border-surface-border px-3 py-1 text-xs tabular-nums text-text-secondary md:px-5">
      {stateLabel(attempt.state)} · {duration || 'Unknown elapsed time'}
    </div>
    <ResultSummary attempt={attempt} metrics={metrics} duration={duration}/>
    <main data-layout="attempt-panes" className="preview-panes min-h-0 flex-1"
      ref={layout} style={{'--timeline-width': split + '%'} as CSSProperties}>
      <Timeline events={events} attemptId={id} active={live} error={error}>
        {(failed || attempt.statusDetail || attempt.endedAt) && <div role="status"
          className="mb-3 rounded-lg border border-surface-border bg-surface-raised p-3 text-sm">
          {failed && <p className="font-semibold">Attempt failed</p>}
          {attempt.statusDetail && <p>{attempt.statusDetail}</p>}
          {attempt.endedAt && Number.isFinite(Date.parse(attempt.endedAt)) && <p>
            结束 <time dateTime={attempt.endedAt}>{new Date(attempt.endedAt).toLocaleString()}</time>
          </p>}
          {failure?.exitCode !== undefined && <p>Process exit code: {failure.exitCode}</p>}
          {failure?.errorType && <p className="break-words font-mono">{failure.errorType} ({failure.source})</p>}
        </div>}
      </Timeline>
      <div role="separator" aria-orientation="vertical" aria-label="Resize panels" aria-valuenow={split}
        aria-valuemin={25} aria-valuemax={75} tabIndex={0}
        className="hidden touch-none cursor-col-resize bg-surface-border hover:bg-accent/40 md:block"
        onKeyDown={event => {
          if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
            event.preventDefault();
            setClamped(split + (event.key === 'ArrowRight' ? 2 : -2));
          }
        }}
        onPointerDown={event => {
          dragging.current = true;
          event.currentTarget.setPointerCapture(event.pointerId);
        }}
        onLostPointerCapture={() => {dragging.current = false;}}
        onPointerMove={event => {
          const rectangle = layout.current?.getBoundingClientRect();
          if (dragging.current && rectangle?.width) setClamped((event.clientX - rectangle.left) / rectangle.width * 100);
        }}
      />
      <AttemptMedia attemptId={id} frames={frames} videos={videos} terminal={terminal} live={live} eventsLoaded={eventsLoaded}/>
    </main>
  </>;
}

createRoot(document.getElementById('root')!).render(<Monitor/>);
