// Run through phase1_preview.py, which starts the isolated preview and fixtures.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {readFile, writeFile, open} from 'node:fs/promises';
import {join} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';

const config = JSON.parse(await readFile(process.argv[2], 'utf8'));
const {baseUrl, chromePath, output, legacyIds, queuedId, cancelledId, unknownId} = config;
const base = new URL(baseUrl);
assert.equal(base.hostname, '127.0.0.1');
assert.equal(base.protocol, 'http:');
const request = await fetch(new URL('/api/attempts', base), {signal: AbortSignal.timeout(15000)});
assert.equal(request.status, 200);
const rows = await request.json();
const archivedRows = rows.filter(row => row.source === 'archive');
const actualIds = [...new Set(archivedRows.flatMap(row => row.legacyAliases))].sort();
assert.deepEqual(actualIds, legacyIds);
assert.equal(new Set(archivedRows.map(row => row.attemptId)).size, archivedRows.length);

const byId = id => rows.find(row => row.attemptId === id);
const byAlias = alias => rows.find(row => row.legacyAliases.includes(alias));
const archiveAlias = 'tron2:tron2_cube_stack_m2_20261128:v2-M2-seed-003';
const archived = byAlias(archiveAlias);
const retryPrefix = 'graspgenx35-stack-a800-xy4-v1:v2-M2-seed-007:';
const failed = byId(retryPrefix + 'attempt-001');
const completed = byId(retryPrefix + 'attempt-002');
assert(archived, archiveAlias);
assert(failed && completed, retryPrefix);
for (const [row, state, active] of [
  [failed, 'error', false], [completed, 'complete', false],
  [byId(queuedId), 'queued', true], [byId(cancelledId), 'cancelled', false],
  [byId(unknownId), 'unknown', false],
]) assert.deepEqual([row?.state, row?.active], [state, active]);

const profile = join(output, 'chrome-profile');
const log = await open(join(output, 'chrome.log'), 'w');
const chrome = spawn(chromePath, [
  '--headless', '--disable-gpu', '--disable-background-networking', '--no-first-run',
  '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required',
  '--window-size=1360,960', '--remote-debugging-port=0', '--user-data-dir=' + profile, 'about:blank',
], {stdio: ['ignore', 'ignore', log.fd]});
await log.close();

async function waitFor(check, label, seconds = 30) {
  const deadline = Date.now() + seconds * 1000;
  let cause;
  while (Date.now() < deadline) {
    try {
      const value = await check();
      if (value) return value;
    } catch (error) {
      cause = error;
    }
    await sleep(150);
  }
  throw new Error('Timed out waiting for ' + label, {cause});
}

let socket;
try {
  const port = await waitFor(async () => (await readFile(join(profile, 'DevToolsActivePort'), 'utf8')).split('\n')[0],
    'Chrome debugging port', 12);
  const targets = await fetch('http://127.0.0.1:' + port + '/json/list', {signal: AbortSignal.timeout(7000)});
  const target = (await targets.json()).find(item => item.type === 'page');
  assert(target);
  socket = new WebSocket(target.webSocketDebuggerUrl);
  await waitFor(() => socket.readyState === WebSocket.OPEN, 'Chrome debugging connection', 8);
  const waiting = new Map();
  let requestId = 0;
  socket.addEventListener('message', message => {
    const response = JSON.parse(message.data);
    waiting.get(response.id)?.(response);
  });
  function cdp(method, params = {}) {
    const id = ++requestId;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        waiting.delete(id);
        reject(new Error('Chrome command timed out: ' + method));
      }, 7500);
      waiting.set(id, response => {
        clearTimeout(timer);
        waiting.delete(id);
        if (response.error) reject(new Error(method + ': ' + response.error.message));
        else resolve(response.result);
      });
      socket.send(JSON.stringify({id, method, params}));
    });
  }
  async function evaluate(expression) {
    const reply = await cdp('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true});
    if (reply.exceptionDetails) throw new Error(reply.exceptionDetails.text);
    return reply.result.value;
  }
  const attempt = 'document.querySelector(\'select[aria-label="Experiment attempt"]\')';
  const scope = 'document.querySelector(\'select[aria-label="Experiment scope"]\')';
  const header = 'document.querySelector(\'[aria-label="Attempt elapsed"]\')?.textContent.trim()';
  const timeline = 'document.querySelector(\'[aria-label="Event timeline"]\')';
  const eventKinds = `Array.from(${timeline}?.querySelectorAll('article strong') ?? [], node => node.textContent)`;
  const optionValues = `Array.from(${attempt}.options, option => option.value)`;
  const selected = id => waitFor(() => evaluate(`${attempt}?.value === ${JSON.stringify(id)}`), id);
  async function openPage(key, value, id) {
    const url = new URL(base);
    url.searchParams.set(key, value);
    const {errorText} = await cdp('Page.navigate', {url: url.href});
    assert(!errorText, errorText);
    await selected(id);
  }
  async function reload(id) {
    await cdp('Page.reload', {ignoreCache: true});
    await waitFor(() => evaluate('performance.getEntriesByType("navigation")[0]?.type === "reload"'), 'reload');
    await selected(id);
  }
  async function choose(selector, value) {
    const encoded = JSON.stringify(value);
    await evaluate(`(() => { const input = ${selector}; input.value = ${encoded};
      input.dispatchEvent(new Event('change', {bubbles: true})); })()`);
    await waitFor(() => evaluate(`${selector}.value === ${encoded}`), value);
  }
  async function status(state) {
    const label = await waitFor(() => evaluate(header), 'status ' + state);
    assert(label.startsWith(state + ' · '), label);
    return label;
  }
  async function screenshot(name) {
    const {data} = await cdp('Page.captureScreenshot', {format: 'png'});
    await writeFile(join(output, name + '.png'), Buffer.from(data, 'base64'));
  }

  await openPage('run', archiveAlias, archived.attemptId);
  assert.equal(await evaluate('new URLSearchParams(location.search).get("attempt")'), archived.attemptId);
  await reload(archived.attemptId);
  await waitFor(() => evaluate(`(() => { const events = ${eventKinds};
    return ['model.request','model.response','metrics.recorded'].every(kind => events.includes(kind))
      && ${timeline}.textContent.includes('reward'); })()`), 'archived model dialogue and score', 60);
  await evaluate(`Array.from(document.querySelectorAll('button'))
    .find(button => button.textContent === 'Play recording')?.click()`);
  const video = await waitFor(() => evaluate(`(() => { const video = document.querySelector('video');
    return video?.readyState >= 1 && video.videoWidth > 0 &&
      {seconds: video.duration, width: video.videoWidth, height: video.videoHeight}; })()`), 'archived video');
  assert(video.seconds > 0);
  await evaluate('document.querySelector("video").play()');
  await waitFor(() => evaluate('document.querySelector("video").currentTime > 0'), 'video playing');
  await evaluate('document.querySelector("video").pause()');
  const archiveStatus = await status('complete');
  await screenshot('archive');

  await openPage('attempt', failed.attemptId, failed.attemptId);
  await waitFor(() => evaluate(`${timeline}?.textContent.includes('Process exit code: 1')`), 'worker exit code');
  const failedStatus = await status('error');
  assert.match(failedStatus, /\d+\.\d s$/);
  await sleep(1700);
  assert.equal(await evaluate(header), failedStatus);
  await screenshot('retry-failed');
  await choose(attempt, completed.attemptId);
  const completedStatus = await status('complete');
  await reload(completed.attemptId);
  assert.equal(await status('complete'), completedStatus);

  await openPage('attempt', queuedId, queuedId);
  const queuedStatus = await status('queued');
  await choose(scope, 'current');
  const current = await evaluate(optionValues);
  assert(current.includes(queuedId));
  assert(!current.includes(cancelledId));
  assert(!current.includes(unknownId));
  await screenshot('owned-queue');
  await choose(scope, 'history');
  const historical = await evaluate(optionValues);
  assert(!historical.includes(queuedId));
  assert(historical.includes(cancelledId));
  await choose(attempt, cancelledId);
  const cancelledStatus = await status('cancelled');
  await screenshot('cancelled-queue');
  await choose(attempt, unknownId);
  const unknownStatus = await status('unknown');
  assert.match(unknownStatus, /Unknown elapsed time$/);
  await sleep(1600);
  assert.equal(await evaluate(header), unknownStatus);

  const standaloneAlias = 'capx:recorded:trial-1';
  let standalone;
  if (config.hasStandalone) {
    const entry = byAlias(standaloneAlias);
    assert.equal(entry?.source, 'standalone');
    await openPage('run', standaloneAlias, entry.attemptId);
    await waitFor(() => evaluate(`${eventKinds}.includes('metrics.recorded')`), 'standalone evaluation metrics');
    standalone = {id: entry.attemptId, status: await status(entry.state)};
  }
  const result = {
    archive: {trials: actualIds.length, attempts: archivedRows.length, status: archiveStatus, video},
    retry: {failed: failedStatus, completed: completedStatus},
    queue: {owned: queuedStatus, cancelled: cancelledStatus, unknown: unknownStatus},
    standalone,
  };
  await writeFile(join(output, 'result.json'), JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify(result));
} finally {
  socket?.close();
  chrome.kill('SIGTERM');
}
