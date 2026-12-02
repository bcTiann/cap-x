import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { CSSProperties, ReactNode } from 'react';
import { CodeBlock } from '../components/CodeBlock';
import { ExecutionDetailDropdown } from '../components/ExecutionDetailDropdown';
import { ImageViewer } from '../components/ImageViewer';
import { ThinkingSection } from '../components/ThinkingSection';
import { stateLabel } from './attempts';
import type { WebEvent } from './events';
import { mediaURL } from './events';
import { ModelReply } from './ModelReply';
import type { ExecutionEntry, ModelEntry, TimelineEntry } from './timelineProjection';
import { object, phaseLabel, projectTimeline, purposeLabel, replyText } from './timelineProjection';

type TimelineProps = {
  events: readonly WebEvent[]; attemptId: string; active: boolean; error?: string;
  className?: string; style?: CSSProperties; children?: ReactNode;
};

const panel = 'rounded-lg border border-surface-border bg-surface-raised p-3';
const rawText = 'whitespace-pre-wrap break-words [overflow-wrap:anywhere] text-sm font-mono';
const control = 'rounded border border-surface-border bg-surface-raised px-2 py-1 text-sm focus-visible:outline-accent';

function Raw({label, body}: {label: string; body: unknown}) {
  const [open, setOpen] = useState(false);
  return <details onToggle={e => setOpen(e.currentTarget.open)}>
    <summary className="cursor-pointer text-sm text-accent">{label}</summary>
    {open && <pre className={'mt-1 ' + rawText}>{typeof body === 'string' ? body : JSON.stringify(body, null, 2)}</pre>}
  </details>;
}

function requestImages(body: unknown) {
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

function ModelCard({entry, active}: {entry: ModelEntry; active: boolean}) {
  const {request, response} = entry;
  const final = response ? replyText(response.data.body) : undefined;
  const content = final?.content ?? entry.content;
  const reasoning = final?.reasoning ?? entry.reasoning;
  const status = response?.data.status;
  return <>
    {entry.model && entry.model.toLowerCase() !== entry.source.id &&
      <p className="mb-1 break-words text-xs text-text-tertiary">{entry.model}</p>}
    {request && <Raw label="原始请求" body={request.data.body}/>}
    {request && <div className="flex flex-wrap gap-2">
      {requestImages(request.data.body).map((image, i) =>
        <ImageViewer key={i} src={image} className="max-h-24 max-w-full cursor-pointer" alt={'请求图片 ' + (i + 1)}/>)}
    </div>}
    {reasoning && <ThinkingSection content={reasoning} locale="zh-CN"/>}
    {content && <ModelReply content={content}/>}
    {active && !response && <p className="mt-2 text-xs text-text-tertiary">正在等待模型回复</p>}
    {response && <div className="mt-2 space-y-1">
      {status != null && <p className="text-xs text-text-tertiary">{/^\d+$/.test(String(status)) ? 'HTTP ' + status : stateLabel(String(status))}</p>}
      <Raw label="原始回复" body={response.data.body}/>
    </div>}
  </>;
}

function ExecutionCard({entry, attemptId, active}: {entry: ExecutionEntry; attemptId: string; active: boolean}) {
  const attachments = mediaURL(attemptId, 'attachments/');
  const output = entry.finish?.data;
  const block = entry.blockId && /^\d+$/.test(entry.blockId) ? Number(entry.blockId) : 0;
  const steps = [...entry.tools.values()].map(({data}) => ({
    toolName: data.tool_name, stepIndex: data.step_index, stepId: data.step_id, text: data.text,
    highlight: data.highlight, status: data.status, details: data.details,
    images: (data.images ?? []).filter(image =>
      image.startsWith(attachments) && /^[a-f0-9]{64}\.(jpg|png)$/.test(image.slice(attachments.length)),
    ),
  }));
  const diagnostics = output
    ? [typeof output.sandbox_rc === 'number' ? '沙箱退出码 ' + output.sandbox_rc : null, output.error_type].filter(Boolean)
    : [];
  return <>
    {entry.start && <CodeBlock code={entry.start.data.code} locale="zh-CN" collapsible/>}
    {diagnostics.length > 0 && <p className="mt-2 text-sm text-text-secondary">{diagnostics.join(' · ')}</p>}
    {output && <div className="mt-2"><Raw label="执行输出" body={output}/></div>}
    <ExecutionDetailDropdown locale="zh-CN" raw blockIndex={block - 1} isExecuting={!output && active} steps={steps}/>
  </>;
}

function entryTitle(entry: TimelineEntry) {
  switch (entry.kind) {
    case 'model':
      return [entry.source.label, purposeLabel(entry.purpose) ?? phaseLabel(entry.phase)].filter(Boolean).join(' · ');
    case 'execution':
      return entry.blockId ? '代码块 ' + entry.blockId : '代码执行';
    case 'phase':
      return phaseLabel(entry.phase) ?? '评测阶段';
    case 'observation':
      return '观察图';
    case 'status':
      return '评测状态';
    case 'log':
      return entry.source.label + '日志';
  }
}

function observationURL(attemptId: string, asset: string) {
  return /^(?:[a-zA-Z0-9_-]+\/)*[a-zA-Z0-9_.-]+\.(?:png|jpe?g)$/i.test(asset) ? mediaURL(attemptId, asset) : undefined;
}

function TimelineCard({entry, attemptId, active}: {entry: TimelineEntry; attemptId: string; active: boolean}) {
  const event = 'event' in entry ? entry.event : undefined;
  const picture = event?.kind === 'observation.frame' ? observationURL(attemptId, event.data.asset) : undefined;
  return <article className={panel} data-timeline-kind={entry.kind} data-timeline-source={entry.source.id}
    data-timeline-phase={entry.phase} data-timeline-purpose={entry.kind === 'model' ? entry.purpose : undefined}
    data-request-id={entry.kind === 'model' ? entry.requestId : undefined}
    data-block-id={entry.kind === 'execution' ? entry.blockId : undefined}>
    <div className="mb-2 flex flex-wrap items-center justify-between gap-x-2 gap-y-1">
      <h4 className="min-w-0 break-words text-sm font-semibold">{entryTitle(entry)}</h4>
      {typeof entry.elapsedMs === 'number' && <span className="text-xs tabular-nums text-text-tertiary">
        {(entry.elapsedMs / 1000).toFixed(1)} s
      </span>}
    </div>
    {entry.kind === 'model' && <ModelCard entry={entry} active={active}/>}
    {entry.kind === 'execution' && <ExecutionCard entry={entry} attemptId={attemptId} active={active}/>}
    {event?.kind === 'attempt.state' && <p className="text-sm text-text-secondary">{stateLabel(event.data.state)}</p>}
    {event?.kind === 'log.message' && <pre className={rawText}>{event.data.text}</pre>}
    {event?.kind === 'observation.frame' && picture &&
      <ImageViewer src={picture} alt={event.data.label ?? '已保存的仿真观察图'} className="max-h-40 max-w-full cursor-pointer"/>}
  </article>;
}

export function Timeline({events, attemptId, active, error, className = '', style, children}: TimelineProps) {
  const [source, setSource] = useState('all');
  const [showLogs, setShowLogs] = useState(false);
  const [follow, setFollow] = useState(active);
  const [pausedAt, setPausedAt] = useState<number>();
  const scroll = useRef<HTMLDivElement>(null);
  const pendingJump = useRef(false);
  const live = useMemo(() => projectTimeline(events, source, Infinity, showLogs), [events, source, showLogs]);
  const shown = useMemo(() => pausedAt === undefined ? live : projectTimeline(events, source, pausedAt, showLogs),
    [events, live, pausedAt, source, showLogs]);
  const hasNew = pausedAt !== undefined && live.latest > pausedAt;

  useLayoutEffect(() => {
    if ((follow || pendingJump.current) && scroll.current) scroll.current.scrollTop = scroll.current.scrollHeight;
    pendingJump.current = false;
  }, [follow, shown]);

  return <section aria-label="事件时间线" className={'flex min-h-0 min-w-0 flex-col ' + className} style={style}>
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-surface-border px-4 py-2">
      <h2 className="text-sm font-semibold">时间线</h2>
      <select aria-label="时间线来源" className={control} value={source} onChange={e => setSource(e.target.value)}>
        <option value="all">全部来源</option>
        {live.sources.map(item => <option value={item.id} key={item.id}>{item.label}</option>)}
      </select>
      <label className="flex items-center gap-1.5 text-sm">
        <input type="checkbox" checked={follow} onChange={e => {
          const enabled = e.target.checked;
          setFollow(enabled);
          setPausedAt(enabled ? undefined : live.lastSeq);
        }}/>
        跟随最新
      </label>
      <label className="flex items-center gap-1.5 text-sm">
        <input type="checkbox" checked={showLogs} onChange={e => setShowLogs(e.target.checked)}/>
        原始仿真日志
      </label>
      {hasNew && <button type="button" aria-label="跳到最新" className={control + ' text-accent'} onClick={() => {
        pendingJump.current = true;
        setPausedAt(live.lastSeq);
      }}>有新内容 · 跳到最新</button>}
    </div>
    <div ref={scroll} aria-label="时间线记录" className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4">
      {children}
      {error && <p role="alert" className="text-sm text-text-secondary">{error}</p>}
      {shown.groups.length === 0 && <p className="text-sm text-text-secondary">
        {source === 'all' ? (active ? '正在等待时间线事件。' : '暂无时间线事件。') : '此来源暂无记录。'}
      </p>}
      {shown.groups.map(group => <section key={group.key} className="min-w-0 space-y-2"
        data-timeline-round={group.round ?? 'unknown'}>
        <h3 className="text-xs font-semibold text-text-secondary">
          {group.round !== undefined ? `第 ${group.round} 轮` : phaseLabel(group.phase) ?? '轮次未知'}
        </h3>
        {group.entries.map(entry => <TimelineCard key={entry.key} entry={entry} attemptId={attemptId} active={active}/>)}
      </section>)}
    </div>
  </section>;
}
