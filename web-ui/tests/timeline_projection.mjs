import assert from 'node:assert/strict';
import test from 'node:test';
import { projectTimeline, replyText } from '../src/preview/timelineProjection.ts';

const event = (seq, kind, data) => ({
  version: 1, attemptId: 'batch:trial:attempt-001', batchId: 'batch', trialId: 'trial',
  timestamp: null, elapsedMs: null, seq, kind, data,
});
const entries = timeline => timeline.groups.flatMap(group => group.entries);
const request = (seq, id, data = {}) => event(seq, 'model.request', {
  request_id: id, body: {model: 'Qwen/Qwen3.8-27B'}, ...data,
});

test('interleaved requests to the same model keep their actual purpose and deduplicate paged deltas', () => {
  const observation = event(0, 'round.phase', {round: 1, phase: 'initial_observation'});
  const coding = request(1, 'code', {round: 1, phase: 'coding', purpose: 'coding', provider: 'qwen'});
  const visual = request(3, 'image-check', {round: 1, phase: 'visual_feedback', purpose: 'visual_differencing', provider: 'qwen'});
  const delta1 = event(2, 'model.delta', {request_id: 'code', reasoning: 'reason', content: 'dra'});
  const delta2 = event(4, 'model.delta', {request_id: 'code', content: 'ft'});
  const reply = event(6, 'model.response', {request_id: 'code', status: 200, body: {
    choices: [{message: {content: 'final code', reasoning_content: 'final reasoning'}}],
  }});
  const timeline = projectTimeline([coding, observation, delta1, visual, delta2, delta2, reply]);
  assert.deepEqual(timeline.groups.map(group => group.round), [1]);
  const rendered = entries(timeline);
  assert.deepEqual(rendered.map(entry => entry.firstSeq), [0, 1, 3]);
  const [, code, image] = rendered;
  assert.equal(code.content, 'draft');
  assert.equal(code.reasoning, 'reason');
  assert.deepEqual(replyText(code.response.data.body), {content: 'final code', reasoning: 'final reasoning'});
  assert.deepEqual([code.phase, code.purpose, image.phase, image.purpose],
    ['coding', 'coding', 'visual_feedback', 'visual_differencing']);
  assert.deepEqual(entries(projectTimeline([observation, coding, visual, reply], 'qwen')).map(card => card.requestId),
    ['code', 'image-check']);
});

test('uses actual other provider and model names and leaves uncertain legacy rounds unknown', () => {
  const legacy = request(1, 'legacy', {turn: 12, role: 'coding'});
  const preflight = request(2, 'probe', {phase: 'preflight', purpose: 'vision_probe'});
  const codex = request(3, 'codex-id', {round: 2, provider: 'Codex', model_id: 'gpt-5.3-codex'});
  const other = request(4, 'other-id', {round: 2, provider: 'Anthropic', model_id: 'claude-sonnet'});
  const unclassified = request(5, 'custom-id', {round: 2, body: {model: 'acme/custom-vlm'}});
  const unknown = event(6, 'model.response', {body: 'record with no request identity'});
  const timeline = projectTimeline([legacy, preflight, codex, other, unclassified, unknown]);
  assert.deepEqual(timeline.groups.map(({round, phase}) => [round, phase]),
    [[undefined, undefined], [undefined, 'preflight'], [2, undefined], [undefined, undefined]]);
  assert.deepEqual(timeline.sources.map(source => source.label),
    ['Qwen', 'Codex', 'Anthropic', 'acme/custom-vlm', 'Unknown source']);
  assert.equal(entries(projectTimeline([other, unclassified], 'anthropic'))[0].model, 'claude-sonnet');
  assert.equal(entries(timeline).at(-1).requestId, undefined);
});

test('joins tool updates, execution start and diagnostics by stable block and step identities', () => {
  const tool = (seq, step_id, status, block_id = '7', step_index = 0) =>
    event(seq, 'tool.step', {block_id, step_id, step_index, status, tool_name: 'check_pose_left', text: 'Test path'});
  const timeline = projectTimeline([
    tool(1, 'tool-a', 'started'),
    event(2, 'execution.started', {block_id: '7', code: 'print(1)', round: 3, phase: 'execution'}),
    tool(3, 'tool-b', 'started'),
    tool(4, 'tool-a', 'rejected'),
    event(5, 'execution.finished', {block_id: '7', sandbox_rc: 1, error_type: 'ValueError', round: 3, phase: 'execution'}),
    tool(6, undefined, 'started', 8, 1),
    tool(7, undefined, 'error', '8', 1),
  ], 'simulation');
  assert.deepEqual(timeline.groups.map(group => group.round), [3, undefined]);
  const [first, second] = entries(timeline);
  assert.deepEqual([...first.tools.values()].map(item => [item.data.step_id, item.data.status]),
    [['tool-a', 'rejected'], ['tool-b', 'started']]);
  assert.equal(first.start.data.code, 'print(1)');
  assert.equal(first.finish.data.error_type, 'ValueError');
  assert.equal(second.tools.size, 1);
  assert.equal([...second.tools.values()][0].data.status, 'error');
});

test('frozen projection keeps old draft text and filters new-content detection to visible events', () => {
  const stored = [
    request(0, 'ongoing'),
    event(1, 'model.delta', {request_id: 'ongoing', content: 'first'}),
    event(2, 'model.delta', {request_id: 'ongoing', content: ' new'}),
    event(3, 'log.message', {model: 'sim', text: 'hidden log'}),
    event(4, 'camera.frame', {sourceId: 'simulation', asset: 'latest.jpg'}),
  ];
  const paused = projectTimeline(stored, 'qwen', 1, false);
  assert.equal(entries(paused)[0].content, 'first');
  assert.equal(paused.latest, 1);
  const live = projectTimeline(stored, 'qwen', Infinity, false);
  assert.equal(entries(live)[0].content, 'first new');
  assert.equal(live.latest, 2);
  assert.equal(projectTimeline(stored, 'simulation', Infinity, false).latest, -1);
  assert.equal(projectTimeline(stored, 'simulation').latest, 3);
});

test('retains explicit empty final text and supports response-API output without fabricating text', () => {
  assert.deepEqual(replyText({choices: [{message: {content: '', reasoning: 'reason'}}]}),
    {content: '', reasoning: 'reason'});
  assert.deepEqual(replyText({output: [{type: 'message', content: [{text: 'response API'}]}]}),
    {content: 'response API', reasoning: undefined});
  assert.deepEqual(replyText({choices: [{}]}), {content: undefined, reasoning: undefined});
});
