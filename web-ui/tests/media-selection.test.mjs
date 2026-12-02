import assert from 'node:assert/strict';
import {test} from 'node:test';
import {savedFrame, selectMedia} from '../src/preview/mediaSelection.ts';

const first = {seq: 1, asset: 'latest.jpg', snapshot: 'attachments/first.jpg'};
const latest = {seq: 2, asset: 'latest.jpg', snapshot: 'attachments/later-snapshot.jpg'};
const combined = {seq: 103, asset: 'evaluation/video_combined.mp4'};
const clip = {seq: 101, asset: 'evaluation/video_turn_02.mp4', turn: 2};

test('auto follows the live camera, then prefers combined recording at completion', () => {
  assert.deepEqual(selectMedia('auto', false, latest, combined, [], {}), {kind: 'frame', frame: latest});
  assert.deepEqual(selectMedia('auto', true, latest, combined, [], {}), {kind: 'video', video: combined});
  assert.deepEqual(selectMedia('camera', true, latest, combined, [], {}), {kind: 'frame', frame: latest});
  assert.deepEqual(selectMedia('recording', false, latest, combined, [], {}), {kind: 'video', video: combined});
});

test('only immutable snapshots are pinnable', () => {
  assert.equal(savedFrame({seq: 1, asset: 'latest.jpg'}), undefined);
  assert.equal(savedFrame({seq: 1, asset: 'latest.jpg', snapshot: 'evaluation/../latest.jpg'}), undefined);
  assert.equal(savedFrame(first).asset, 'attachments/first.jpg');
  const observation = {seq: 3, asset: 'evaluation/visual_feedback_00.png', live: false};
  assert.equal(savedFrame(observation).asset, observation.asset);
  assert.equal(savedFrame({...observation, asset: 'trial_01/visual_feedback_00.png'}).asset,
    'trial_01/visual_feedback_00.png');
  assert.equal(savedFrame({...observation, asset: 'https://example.test/secret.png'}), undefined);
});

test('pinned and compared observations survive later frames and completion', () => {
  const a = savedFrame(first);
  const b = savedFrame(latest);
  assert.deepEqual(selectMedia('a', true, latest, combined, [], {a}), {kind: 'frame', frame: a});
  assert.deepEqual(selectMedia('compare', true, latest, combined, [], {a, b}), {kind: 'compare', a, b});
  assert.deepEqual(selectMedia({snapshot: a}, true, latest, combined, [], {}), {kind: 'frame', frame: a});
  assert.deepEqual(selectMedia('camera', true, latest, combined, [], {a, b}), {kind: 'frame', frame: latest});
});

test('recorded per-turn clips are selectable and available without a combined video', () => {
  assert.deepEqual(selectMedia({clip: clip.asset}, true, latest, combined, [clip], {}), {kind: 'video', video: clip});
  assert.deepEqual(selectMedia('auto', true, undefined, undefined, [clip], {}), {kind: 'video', video: clip});
});

test('missing or failed video falls back to the latest frame, then empty state', () => {
  assert.deepEqual(selectMedia('recording', true, latest, undefined, [], {}), {kind: 'frame', frame: latest});
  assert.deepEqual(selectMedia('auto', true, undefined, undefined, [], {}), {kind: 'empty'});
});
