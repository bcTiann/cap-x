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
export const stateLabel = (state: string) => state.replace(/_/g, ' ');

export function visibleAttempts(attempts: Attempt[], scope: AttemptScope, search: string) {
  const query = search.trim().toLowerCase();
  return attempts.filter(attempt => (scope === 'all' || (scope === 'current') === (attempt.active === true))
    && [attempt.attemptId, attempt.batchLabel, attempt.task, attempt.model, attempt.profile, stateLabel(attempt.state)]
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
