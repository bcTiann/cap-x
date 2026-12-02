// Run the isolated cutover via phase5_dashboard.py.
// For an already running modern dashboard, use:
//   node web-ui/tests/phase5_dashboard.mjs --existing URL ATTEMPT_ID [OUTPUT_DIR]
import assert from 'node:assert/strict';
import {mkdir, mkdtemp, readFile, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {waitFor, withChrome} from './chrome.mjs';

const [argument, url, attemptId, outputPath] = process.argv.slice(2);
const existing = argument === '--existing';
assert(argument && (!existing || (url && attemptId)),
  'Use a fixture configuration file or --existing URL ATTEMPT_ID [OUTPUT_DIR].');
const config = existing
  ? {
      baseUrl: url, retry: attemptId, mode: 'existing',
      chromePath: process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
      output: outputPath ? resolve(outputPath) : await mkdtemp(join(tmpdir(), 'capx-phase5-existing.')),
    }
  : JSON.parse(await readFile(argument, 'utf8'));
const {baseUrl, output, mode, chromePath} = config;
const base = new URL(baseUrl);
assert.equal(base.hostname, '127.0.0.1');
assert.equal(base.protocol, 'http:');
await mkdir(output, {recursive: true});

const encoded = encodeURIComponent;
const attemptPath = identifier => '/api/attempts/' + encoded(identifier);

async function request(path, options) {
  const response = await fetch(new URL(path, base), {signal: AbortSignal.timeout(12000), ...options});
  assert(response.ok, `${response.status} from ${path}`);
  return response;
}

async function readJson(path) {
  return (await request(path)).json();
}

async function checkVideo(path) {
  assert(path.endsWith('video_combined.mp4'), path);
  const response = await request(path, {headers: {Range: 'bytes=0-15'}});
  assert.equal(response.status, 206);
  assert.equal(response.headers.get('content-type'), 'video/mp4');
  assert.match(response.headers.get('content-range'), /^bytes 0-15\/\d+$/);
  assert.equal((await response.arrayBuffer()).byteLength, 16);
}

const result = await withChrome({chromePath, output}, async ({cdp, evaluate, screenshot}) => {
  const el = selector => `document.querySelector(${JSON.stringify(selector)})`;
  const wait = (expression, label) => waitFor(() => evaluate(expression), label, 45);
  const selector = el('select[aria-label="选择试次"]');
  const timeline = el('[aria-label="时间线记录"]');
  const modernVideo = '[aria-label="相机与录像"] video';
  const metric = key => el(`[data-metric="${key}"] dd`);
  const metricText = key => `${metric(key)}?.textContent.trim()`;
  const scoredReward = `(() => {
    const text = ${metricText('reward')};
    return text && Number.isFinite(Number(text)) ? text : false;
  })()`;

  async function open(kind, value, identifier) {
    const destination = new URL(base);
    destination.searchParams.set(kind, value);
    await cdp('Page.navigate', {url: destination.href});
    await wait(`${selector}?.value === ${JSON.stringify(identifier)}`, 'selected ' + identifier);
  }

  async function play(videoSelector) {
    const video = el(videoSelector);
    await wait(`${video}?.readyState >= 1`, 'video metadata');
    const relative = await evaluate(`${video}.getAttribute('src')`);
    await checkVideo(relative);
    await evaluate(`${video}.play()`);
    await wait(`${video}.currentTime > 0.15`, 'video playback');
    await evaluate(`${video}.pause()`);
    return relative;
  }

  if (mode === 'legacy') {
    await open('run', config.legacyLink, config.legacyLink);
    assert.equal(await evaluate('document.title'), '运行观察台 · CaP-X');
    await wait(`${el('#run-mode')}?.textContent === '运行结束'`, 'legacy terminal state');
    await wait(`${el('#events')}?.textContent.includes(${JSON.stringify(config.offlineText)})`, 'legacy shows offline progress');
    assert.match(await evaluate(`${el('#run-summary')}.textContent`), /叠放达标/);
    const video = await play('#camera-video');
    await screenshot('legacy-fallback');
    return {legacyLink: config.legacyLink, video};
  }

  assert(config.retry);
  const rows = await readJson('/api/attempts');
  if (mode === 'active' || mode === 'restored') {
    const failed = rows.find(row => row.attemptId === config.failed);
    const retry = rows.find(row => row.attemptId === config.retry);
    assert.equal(failed?.state, 'error');
    assert.equal(retry?.state, mode === 'active' ? 'running' : 'complete');
    const archived = rows.find(row => row.legacyAliases?.includes(config.archiveLink));
    assert.equal(archived?.source, 'archive');
    await open('run', config.archiveLink, archived.attemptId);
    assert.equal(await evaluate('new URLSearchParams(location.search).get("attempt")'), archived.attemptId);
    await wait(scoredReward, 'archived reward');
    if (mode === 'restored') await screenshot('archived-old-link');

    await open('attempt', config.failed, config.failed);
    await wait(`${timeline}?.textContent.includes('进程退出码 17')`, 'failed attempt retained');
    if (mode === 'restored') await screenshot('failed-attempt-deep-link');
    await open('run', config.legacyLink, config.retry);
    assert.equal(await evaluate('new URLSearchParams(location.search).get("attempt")'), config.retry);
  } else {
    await open('attempt', config.retry, config.retry);
  }

  if (mode === 'active') {
    await wait(`${el('[aria-label="试次耗时"]')}?.textContent.includes('运行中')`, 'active worker');
    await wait(`${timeline}?.textContent.includes("observe_object('red cube')")`, 'first model reply');
    await screenshot('modern-running');
    return {running: config.retry, failed: config.failed};
  }

  // Navigate by the direct attempt URL once more after restoring the modern dashboard.
  if (!existing) await open('attempt', config.retry, config.retry);
  const detail = await readJson(attemptPath(config.retry));
  assert.equal(detail.state, 'complete');
  const task = await wait(`['已达标', '未达标'].includes(${metricText('task_completed')}) && ${metricText('task_completed')}`, 'task result');
  const reward = await wait(scoredReward, 'scored reward');
  let placement;
  if (mode === 'restored') {
    assert.equal(task, '已达标');
    assert.equal(reward, '1');
    placement = await wait(`${metric('placement_error_mm')}?.textContent.trim()`, 'placement error');
    assert.match(placement, /^4(?:\.0)?\s*mm$/);
    const logs = `Array.from(document.querySelectorAll('label'))
      .find(label => label.textContent.trim() === '原始仿真日志')?.querySelector('input')`;
    await evaluate(`${logs}.click()`);
    await wait(`${timeline}?.textContent.includes(${JSON.stringify(config.offlineText)})`, 'modern retained offline progress');
  }

  const image = await wait(`(() => {
    const step = Array.from(document.querySelectorAll('[data-step-id]'))
      .find(step => step.dataset.toolStatus === 'succeeded' && step.querySelector('img'));
    const image = step?.querySelector('img');
    return image?.complete && image.naturalWidth && image.getAttribute('src');
  })()`, 'tool step with a decoded attachment');
  assert.match(image, /^\/media\/.+\/attachments\/[a-f0-9]{64}\.(jpg|png)$/);
  assert.match((await request(image)).headers.get('content-type'), /^image\//);
  const video = await play(modernVideo);
  await evaluate(`Array.from(document.querySelectorAll('[data-step-id] img'))
    .find(node => node.getAttribute('src') === ${JSON.stringify(image)})
    ?.closest('[data-step-id]')?.scrollIntoView({block:'center'})`);
  await screenshot('modern-completed');
  return {attemptId: config.retry, task, reward, placement, image, video};
});

await writeFile(join(output, 'result.json'), JSON.stringify(result, null, 2) + '\n');
console.log(JSON.stringify(result));
