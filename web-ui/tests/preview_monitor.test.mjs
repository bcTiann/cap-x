import assert from 'node:assert/strict';
import {test} from 'node:test';
import {resolveAttempt, stateLabel, statusDetailLabel, visibleAttempts} from '../src/preview/attempts.ts';
import {readEventPage} from '../src/preview/eventCursor.ts';
import {displayMetric, mainMetrics} from '../src/preview/metrics.ts';

const first = {attemptId: 'batch:seed-003:attempt-001', batchId: 'batch', profile: 'M2',
  task: 'cube-stack', state: 'error', source: 'archive'};
const second = {...first, attemptId: 'batch:seed-003:attempt-002', state: 'running',
  source: 'current', active: true};
const event = (attemptId, seq, version = 1) => ({attemptId, seq, version});

test('refreshing the retry id preserves the selected attempt and old aliases prefer current', () => {
  const legacy = 'tron2:batch:seed-003';
  const rows = [{...first, legacyAliases: [legacy]}, {...second, legacyAliases: [legacy]}];
  assert.equal(resolveAttempt(rows, second.attemptId, null), second.attemptId);
  assert.equal(resolveAttempt(rows, '', legacy), second.attemptId);
  assert.equal(resolveAttempt(rows, first.attemptId, null), first.attemptId);
  assert.deepEqual(visibleAttempts(rows, 'current', 'stack'), [rows[1]]);
  assert.deepEqual(visibleAttempts(rows, 'history', 'attempt-001'), [rows[0]]);
  assert.deepEqual(visibleAttempts(rows, 'all', '运行中'), [rows[1]]);
  assert.deepEqual(visibleAttempts(rows, 'all', 'running'), [rows[1]]);
});

test('a late response for a previous attempt cannot append events or advance the next cursor', () => {
  const transformed = readEventPage(second.attemptId, 4, {
    events: [event(first.attemptId, 105), event(second.attemptId, 6), event(second.attemptId, 5),
      event(second.attemptId, 6), event(second.attemptId, 3), event(second.attemptId, 5000, 2)],
    next: 5000,
  });
  assert.deepEqual(transformed.events.map(value => value.seq), [5, 6]);
  assert.equal(transformed.next, 6);
  assert.equal(readEventPage(second.attemptId, 6, {events: [event(first.attemptId, 106)], next: 106}).next, 6);
});

test('score zero and false outcomes stay meaningful and unknown metrics are shown', () => {
  assert.equal(displayMetric({key: 'reward', value: 0}).value, '0');
  assert.equal(displayMetric({key: 'task_completed', value: false}).value, '未达标');
  assert.equal(displayMetric({key: 'placement_error_mm', value: 2}).unit, 'mm');
  assert.equal(displayMetric({key: 'custom', value: 15, unit: 'Hz'}).unit, 'Hz');
  assert.equal(displayMetric({key: 'custom', value: 15}).unit, '单位未知');
  assert.equal(displayMetric({key: 'custom', value: null, unit: 'Hz'}).value, '未知');
  assert.deepEqual(mainMetrics([]).map(metric => metric.value), [null, null]);
});

test('localizes known attempt details without editing worker evidence', () => {
  assert.equal(stateLabel('complete'), '已完成');
  assert.equal(statusDetailLabel('Evaluation complete.'), '评测已完成。');
  assert.equal(statusDetailLabel('Evaluation worker exited with status -9.'), '评测进程已退出，退出码为 -9。');
  const raw = 'Worker timed out at TryMove(x=31).';
  assert.equal(statusDetailLabel(raw), raw);
});
