export type Attempt = {
  attemptId: string; batchId: string; trialId: string; seed?: number | null; profile: string;
  robot: string; task: string; model: string; state: string; active?: boolean; terminal?: boolean;
  startedAt?: string | null; endedAt?: string | null; elapsedMs?: number | null;
  statusDetail?: string; legacyAliases?: string[]; batchLabel?: string; source?: string;
  failure?: {exitCode?: number; errorType?: string; source?: string};
};

export type AttemptScope = 'all' | 'current' | 'history';

const terminalStates = new Set(['complete', 'error', 'interrupted', 'not_started', 'cancelled', 'replaced']);

export const isTerminal = (attempt: Attempt) => attempt.terminal ?? terminalStates.has(attempt.state);
const stateLabels: Record<string, string> = {
  queued: '排队中', pending: '排队中', running: '运行中', finishing: '正在归档', finalizing: '正在归档',
  complete: '已完成', completed: '已完成', error: '出错', interrupted: '已中断',
  not_started: '未启动', cancelled: '已取消', replaced: '已被后续试次替代',
  superseded: '已被后续试次替代', unknown: '状态未知',
  ok: '成功', success: '成功', succeeded: '成功', failed: '失败',
};

export const stateLabel = (state: string) =>
  Object.hasOwn(stateLabels, state) ? stateLabels[state] : state.replaceAll('_', ' ');

// Translate the dashboard's status messages while keeping unrecognized worker details verbatim.
const statusDetails: Record<string, string> = {
  'Evaluation complete.': '评测已完成。',
  'The evaluation stopped with an error.': '评测因错误停止。',
  'The evaluation was interrupted.': '评测已中断。',
  'The batch ended before this attempt started.': '批次已结束，此试次尚未启动。',
  'The evaluation was cancelled.': '评测已取消。',
  'A later attempt took over this trial.': '后续试次已接管此任务。',
  'The batch stopped before this attempt could start.': '批次已停止，此试次尚未启动。',
  'The dashboard could not be started.': '看板启动失败。',
  'The simulation worker could not be prepared.': '仿真进程准备失败。',
  'The model service could not be started.': '模型服务启动失败。',
  'The vision preflight failed.': '视觉预检失败。',
  'The connection to the evaluation worker was lost.': '与评测进程的连接已中断。',
  'The worker artifacts could not be downloaded.': '无法下载评测产物。',
  'The evaluation worker reported an error.': '评测进程报告了错误。',
  'The evaluation could not finish archiving its artifacts.': '评测产物归档未完成。',
  'No requested GPU could be reserved.': '未能预留所需的 GPU。',
  'The worker did not produce a complete trial record.': '评测进程未生成完整的试次记录。',
  'The evaluation worker could not be started.': '评测进程启动失败。',
  "The previous worker's artifacts could not be recovered.": '无法恢复上一次评测的产物。',
  'The previous attempt was recovered before this one started.': '此试次开始前，已恢复上一次试次的记录。',
  'The remote supervisor did not save an exit status.': '远端监控进程未保存退出状态。',
  'The scored trial contains an execution error.': '计分记录包含执行错误。',
  'Queued by the active launcher.': '当前启动器已将此试次加入队列。',
  'Evaluation worker is running.': '评测进程正在运行。',
  'Evaluation ended. The launcher is archiving artifacts.': '评测已结束，启动器正在归档产物。',
  'The worker exited successfully, but a scored result is unavailable.': '评测进程已退出，暂未找到得分记录。',
  'No recent evidence confirms that this attempt is active.': '近期没有活动记录，无法确认此试次仍在运行。',
  "This attempt's status could not be confirmed.": '无法确认此试次的状态。',
};

export function statusDetailLabel(detail: string) {
  const exit = /^Evaluation worker exited with status (-?\d+)\.$/.exec(detail);
  if (exit) return `评测进程已退出，退出码为 ${exit[1]}。`;
  return Object.hasOwn(statusDetails, detail) ? statusDetails[detail] : detail;
}

export function visibleAttempts(attempts: Attempt[], scope: AttemptScope, search: string) {
  const query = search.trim().toLowerCase();
  return attempts.filter(attempt => (scope === 'all' || (scope === 'current') === (attempt.active === true))
    && [attempt.attemptId, attempt.batchLabel, attempt.task, attempt.model, attempt.profile, attempt.state.replaceAll('_', ' '), stateLabel(attempt.state)]
      .join(' ').toLowerCase().includes(query));
}

export function resolveAttempt(attempts: Attempt[], selection: string, legacy: string | null) {
  const current = attempts.find(attempt => attempt.attemptId === selection);
  if (current) return current.attemptId;
  const previous = selection || legacy;
  const aliases = previous ? attempts.filter(attempt => attempt.legacyAliases?.includes(previous)) : [];
  return (aliases.find(attempt => attempt.source === 'current') ?? aliases[0] ?? attempts[0])?.attemptId;
}

export async function getJson<T>(url: string, signal: AbortSignal): Promise<T> {
  const response = await fetch(url, {cache: 'no-store', signal});
  if (!response.ok) throw new Error('HTTP ' + response.status);
  return response.json();
}
