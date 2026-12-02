import type { Metric } from './events';

const fields: Record<string, {label: string; unit?: string}> = {
  task_completed: {label: '任务结果'}, reward: {label: '奖励', unit: ''},
  final_lift_cm: {label: '最终抬升', unit: 'cm'}, placement_error_mm: {label: '摆放误差', unit: 'mm'},
  table_peak_normal_n: {label: '桌面峰值法向力', unit: 'N'},
  table_contact_duration_sim_s: {label: '桌面接触时长', unit: 's'},
  episode_wall_sec: {label: '试次运行时间', unit: 's'}, executed_code_blocks: {label: '已执行代码块', unit: '个'},
  video_frames: {label: '录像帧数', unit: '帧'}, cube_placed: {label: '方块已放置'},
};

export function displayMetric(metric: Metric) {
  const value = metric.value;
  const definition = fields[metric.key];
  const label = definition?.label ?? metric.key;
  if (value === null || value === '' || typeof value === 'number' && !Number.isFinite(value)) {
    return {label, value: '未知', unit: undefined};
  }
  if (typeof value === 'boolean') {
    return {label, value: metric.key === 'task_completed' ? (value ? '已达标' : '未达标') : (value ? '是' : '否'), unit: undefined};
  }
  const knownUnit = typeof metric.unit === 'string' ? metric.unit : definition?.unit;
  const unit = knownUnit ?? (typeof value === 'number' ? '单位未知' : undefined);
  return {label, value: typeof value === 'number' ? value.toLocaleString('zh-CN', {maximumFractionDigits: 3}) : value, unit};
}

export function mainMetrics(metrics: Metric[]) {
  const task = metrics.find(metric => metric.key === 'task_completed');
  const reward = metrics.find(metric => metric.key === 'reward');
  const preferred = ['placement_error_mm', 'final_lift_cm', 'table_peak_normal_n'];
  return [
    task ?? {key: 'task_completed', value: null},
    reward ?? {key: 'reward', value: null},
    ...preferred.flatMap(key => metrics.find(metric => metric.key === key) ?? []).slice(0, 3),
  ];
}
