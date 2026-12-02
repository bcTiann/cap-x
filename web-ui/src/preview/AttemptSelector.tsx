import type { Attempt, AttemptScope } from './attempts';

type Props = {
  attempts: Attempt[]; selected: string; scope: AttemptScope; search: string; error: string;
  onChoose: (id: string) => void; onScope: (scope: AttemptScope) => void; onSearch: (search: string) => void;
};

const control = 'min-h-9 max-w-full rounded-md border border-surface-border bg-surface-raised px-2 text-sm';

export function AttemptSelector({attempts, selected, scope, search, error, onChoose, onScope, onSearch}: Props) {
  const batches = new Map<string, Attempt[]>();
  for (const attempt of attempts) {
    const rows = batches.get(attempt.batchId) ?? [];
    rows.push(attempt);
    batches.set(attempt.batchId, rows);
  }
  return <div className="flex flex-wrap items-center gap-2 border-b border-surface-border px-3 py-2.5 md:px-5">
    <select aria-label="Experiment scope" className={control} value={scope}
      onChange={event => onScope(event.target.value as AttemptScope)}>
      <option value="all">全部试次</option><option value="current">当前运行</option><option value="history">历史记录</option>
    </select>
    <input aria-label="Search experiments" className={control + ' min-w-0 flex-1 md:flex-none'} placeholder="搜索批次、任务或模型"
      value={search} onChange={event => onSearch(event.target.value)}/>
    <select aria-label="Experiment attempt" className={control + ' w-full min-w-0 truncate md:w-auto'}
      value={attempts.some(attempt => attempt.attemptId === selected) ? selected : ''}
      onChange={event => onChoose(event.target.value)}>
      <option value="" disabled>选择试次</option>
      {[...batches].map(([batch, rows]) => <optgroup key={batch} label={rows[0].batchLabel ?? batch}>
        {rows.map(attempt => <option key={attempt.attemptId} value={attempt.attemptId}>
          {attempt.task} · {attempt.profile}{attempt.seed == null ? '' : ' · seed ' + attempt.seed}
          {' · ' + attempt.attemptId.split(':').at(-1)}
        </option>)}
      </optgroup>)}
    </select>
    {error && <span role="alert" className="text-sm text-text-secondary">{error}</span>}
  </div>;
}
