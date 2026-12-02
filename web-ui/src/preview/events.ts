import type { ExecutionStepStatus } from '../types/messages';

export type EvaluationPhase = 'initial_observation' | 'coding' | 'execution' | 'visual_feedback' | 'preflight';
export type RequestPurpose = 'coding' | 'visual_differencing' | 'vision_probe';

type Coordinates = {round?: number; phase?: EvaluationPhase};
type ModelData = {
  request_id?: string; model?: string; model_id?: string; provider?: string;
  purpose?: RequestPurpose; role?: string;
};
type BlockData = {block_id?: string | number};

export type Metric = {key: string; value: string | number | boolean | null; unit?: string};

export type EventPayloads = {
  'attempt.state': {state: string; reason?: string};
  'round.phase': Coordinates;
  'model.request': ModelData & {body: unknown};
  'model.delta': ModelData & {content?: string; reasoning?: string};
  'model.response': ModelData & {body: unknown; status?: string | number};
  'execution.started': BlockData & {code: string};
  'execution.finished': BlockData & {
    stdout?: string; stderr?: string; sandbox_rc?: number; error_type?: string;
    reward?: number; task_completed?: boolean;
  };
  'tool.step': BlockData & {
    tool_name: string; step_index: number; step_id?: string; status?: ExecutionStepStatus;
    details?: Record<string, unknown>; highlight?: boolean; text: string; images?: string[];
  };
  'log.message': {text: string; model?: string; provider?: string};
  'camera.frame': {sourceId: string; asset: string; snapshotAsset?: string};
  'observation.frame': {sourceId: string; asset: string; label?: string; turn?: number};
  'media.ready': {sourceId: string; asset: string; mediaType: 'video'; turn?: number};
  'metrics.recorded': {metrics: Metric[]};
};

export type WebEvent = {[K in keyof EventPayloads]: {
  version: 1; attemptId: string; batchId: string; trialId: string;
  seq: number; timestamp: string | null; elapsedMs: number | null;
  kind: K; data: EventPayloads[K] & Coordinates;
}}[keyof EventPayloads];

export type EventOf<K extends keyof EventPayloads> = Extract<WebEvent, {kind: K}>;
export type EventPage = {events: WebEvent[]; next: number};

export const eventsURL = (id: string) => '/api/attempts/' + encodeURIComponent(id) + '/events';
export const mediaURL = (id: string, asset: string) =>
  '/media/' + encodeURIComponent(id) + '/' + asset.split('/').map(encodeURIComponent).join('/');
