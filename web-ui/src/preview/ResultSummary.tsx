import type { Attempt } from './attempts';
import type { Metric } from './events';
import { displayMetric, mainMetrics } from './metrics';

export function ResultSummary({attempt, metrics, duration}: {attempt: Attempt; metrics: Metric[]; duration: string}) {
  const primary = mainMetrics(metrics);
  const additional = metrics.filter(metric => !primary.some(item => item.key === metric.key));
  function item(metric: Metric, compact = false) {
    const display = displayMetric(metric);
    const emphasis = metric.key === 'task_completed' && metric.value === true ? ' text-green-400' : '';
    return <div key={metric.key} data-metric={metric.key} className="min-w-0">
      <dt className="break-words text-xs text-text-secondary">{display.label}</dt>
      <dd className={(compact ? 'text-sm' : 'font-semibold') + ' break-words tabular-nums' + emphasis}>
        {display.value}{display.unit && <span className="ml-1 text-xs font-normal text-text-secondary">{display.unit}</span>}
      </dd>
    </div>;
  }

  return <section aria-label="Trial summary" className="border-b border-surface-border bg-surface-raised/40 px-3 py-2.5 md:px-5">
    <p className="mb-2 break-words text-xs text-text-secondary">{attempt.task} · {attempt.robot} · {attempt.model}</p>
    <dl className="grid grid-cols-3 gap-x-4 gap-y-2 sm:flex sm:flex-wrap sm:gap-x-8">
      {primary.slice(0, 2).map(metric => item(metric))}
      <div data-metric="elapsed" className="min-w-0">
        <dt className="text-xs text-text-secondary">耗时</dt>
        <dd className="font-semibold tabular-nums">{duration || '未知'}</dd>
      </div>
      {primary.slice(2).map(metric => item(metric))}
    </dl>
    {additional.length > 0 && <details aria-label="Recorded metrics" className="mt-2 text-sm">
      <summary className="text-accent">更多指标</summary>
      <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-2 sm:grid-cols-4 lg:grid-cols-6">
        {additional.map(metric => item(metric, true))}
      </dl>
    </details>}
  </section>;
}
