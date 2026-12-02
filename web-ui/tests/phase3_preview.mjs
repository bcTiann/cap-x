// Run through phase3_preview.py to provide the recorded and live fixtures.
import assert from 'node:assert/strict';
import {readFile, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';
import {waitFor, withChrome} from './chrome.mjs';

const {baseUrl, chromePath, output, replayId, liveId, unrecordedId, slowId} =
  JSON.parse(await readFile(process.argv[2], 'utf8'));
const base = new URL(baseUrl);
assert.equal(base.hostname, '127.0.0.1');
assert.equal(base.protocol, 'http:');

async function request(path, method = 'GET') {
  const response = await fetch(new URL(path, base), {method, signal: AbortSignal.timeout(15000)});
  assert.equal(response.status, 200, path);
  return response.json();
}

const counts = {requests: 0, deltas: 0};
let after = -1;
let lastRequest;
while (true) {
  const page = await request('/api/attempts/' + encodeURIComponent(replayId) + '/events?after=' + after);
  if (!page.events.length) break;
  for (const event of page.events) {
    assert.equal(event.attemptId, replayId);
    if (event.kind === 'model.request') {
      counts.requests += 1;
      lastRequest = event.data.request_id;
    }
    if (event.kind === 'model.delta') counts.deltas += 1;
  }
  assert(page.next > after, 'Event cursor must advance.');
  after = page.next;
}
assert.deepEqual(counts, {requests: 8, deltas: 2535});

const archiveAlias = 'tron2:tron2_cube_stack_m2_20261128:v2-M2-seed-003';
const rows = await request('/api/attempts');
const archive = rows.find(row => row.legacyAliases.includes(archiveAlias));
assert(archive, archiveAlias);

await withChrome({chromePath, output}, async ({cdp, evaluate, screenshot}) => {
  const element = selector => `document.querySelector(${JSON.stringify(selector)})`;
  const attempt = element('select[aria-label="选择试次"]');
  const entries = element('[aria-label="时间线记录"]');
  const media = element('[aria-label="相机与录像"]');
  const video = element('[aria-label="相机与录像"] video');
  const figures = `Array.from(${media}.querySelectorAll('figure img'), image => image.getAttribute('src'))`;
  const source = element('select[aria-label="时间线来源"]');
  const separator = element('[aria-label="调整面板大小"]');
  const modelCards = '[data-timeline-kind="model"]';
  const wait = (expression, label, seconds) => waitFor(() => evaluate(expression), label, seconds);
  const matched = id => wait(`${attempt}?.value === ${JSON.stringify(id)}`, 'attempt ' + id);

  async function open(id, alias) {
    const url = new URL(base);
    url.searchParams.set(alias ? 'run' : 'attempt', alias || id);
    await cdp('Page.navigate', {url: url.href});
    await matched(id);
  }

  async function select(selector, value) {
    const encoded = JSON.stringify(value);
    await evaluate(`(() => {
      const field = ${selector};
      field.value = ${encoded};
      field.dispatchEvent(new Event('change', {bubbles: true}));
    })()`);
    await wait(`${selector}?.value === ${encoded}`, 'selection ' + value);
  }

  async function click(name) {
    const button = `Array.from(document.querySelectorAll('button'))
      .find(button => button.textContent.trim() === ${JSON.stringify(name)} || button.getAttribute('aria-label') === ${JSON.stringify(name)})`;
    await wait(`Boolean(${button})`, 'button ' + name);
    await evaluate(`${button}.click()`);
  }

  async function readyImage(path = '/latest.jpg') {
    return wait(`(() => {
      const image = ${media}?.querySelector('img');
      const url = image?.getAttribute('src');
      return image?.complete && image.naturalWidth > 0 && url?.includes(${JSON.stringify(path)}) && url;
    })()`, 'decoded camera image ' + path);
  }

  await open(replayId);
  const finalCard = `Array.from(document.querySelectorAll(${JSON.stringify(modelCards)}))
    .some(card => card.dataset.requestId === ${JSON.stringify(lastRequest)})`;
  await wait(finalCard, 'last paginated request', 60);
  assert.equal(await evaluate(`document.querySelectorAll(${JSON.stringify(modelCards)}).length`), 8);
  await wait(`${element('[aria-label="试次摘要"] [data-metric="reward"] dd')}?.textContent.trim() === '1'`,
    'recorded stack reward');
  await wait(`${element('[aria-label="试次摘要"] [data-metric="task_completed"] dd')}?.textContent.trim() === '已达标'`,
    'recorded success summary');
  await wait(`${video}?.readyState >= 1`, 'default combined recording');
  const combined = await evaluate(`${video}.getAttribute('src')`);
  assert(combined.endsWith('video_combined.mp4'), combined);
  await evaluate(`${video}.play()`);
  await wait(`${video}.currentTime > 0.15`, 'combined recording playback');
  const duration = await evaluate(`${video}.duration`);
  await evaluate(`(() => { const player = ${video}; player.pause(); player.currentTime = player.duration / 2; })()`);
  await wait(`!${video}.seeking && Math.abs(${video}.currentTime - ${duration / 2}) < 0.25`, 'video seek');
  await click('最新画面');
  assert((await readyImage()).includes('/latest.jpg'));
  await cdp('Page.reload', {ignoreCache: true});
  await wait('performance.getEntriesByType("navigation")[0]?.type === "reload"', 'actual page reload');
  await matched(replayId);
  await wait(finalCard, 'last request after reload', 60);
  assert.equal(await evaluate(`document.querySelectorAll(${JSON.stringify(modelCards)}).length`), 8);

  const start = await wait(`(() => { const sash = ${separator};
    if (!sash || !sash.offsetWidth) return false;
    const r = sash.getBoundingClientRect();
    return {x: r.left + r.width / 2, y: r.top + 28, position: Number(sash.getAttribute('aria-valuenow'))};
  })()`, 'desktop panel separator');
  await cdp('Input.dispatchMouseEvent', {type: 'mousePressed', x: start.x, y: start.y, button: 'left', buttons: 1, clickCount: 1});
  await cdp('Input.dispatchMouseEvent', {type: 'mouseMoved', x: start.x + 65, y: start.y, button: 'left', buttons: 1});
  await cdp('Input.dispatchMouseEvent', {type: 'mouseReleased', x: start.x + 65, y: start.y, button: 'left', buttons: 0, clickCount: 1});
  const dragged = await wait(`Number(${separator}.getAttribute('aria-valuenow')) > ${start.position} &&
    Number(${separator}.getAttribute('aria-valuenow'))`, 'pointer resize');
  await evaluate(`${separator}.focus()`);
  await cdp('Input.dispatchKeyEvent', {type: 'rawKeyDown', key: 'ArrowRight', code: 'ArrowRight', windowsVirtualKeyCode: 39});
  await cdp('Input.dispatchKeyEvent', {type: 'keyUp', key: 'ArrowRight', code: 'ArrowRight', windowsVirtualKeyCode: 39});
  await wait(`Number(${separator}.getAttribute('aria-valuenow')) > ${dragged}`, 'keyboard resize');
  await screenshot('successful-replay');

  await cdp('Emulation.setDeviceMetricsOverride', {width: 420, height: 840, deviceScaleFactor: 1, mobile: false});
  await wait(`(() => {
    const panel = ${element('[aria-label="事件时间线"]')};
    const camera = ${media};
    return window.innerWidth === 420 && panel && camera && camera.getBoundingClientRect().top >= panel.getBoundingClientRect().bottom - 1
      && document.documentElement.scrollWidth <= 421;
  })()`, '420px vertical layout');
  await screenshot('mobile-stacked');
  await cdp('Emulation.clearDeviceMetricsOverride');

  await open(archive.attemptId, archiveAlias);
  assert.equal(await evaluate('new URLSearchParams(location.search).get("attempt")'), archive.attemptId);
  const perTurn = element('select[aria-label="分轮录像"]');
  const clip = await wait(`${perTurn}?.options[1]?.value`, 'legacy per-turn clip', 60);
  await select(perTurn, clip);
  const clipSource = await wait(`${video}?.readyState >= 1 && ${video}.getAttribute('src')`, 'legacy clip ready');
  assert(clipSource.endsWith(clip), clipSource);
  await screenshot('legacy-per-turn');

  await open(liveId);
  assert((await readyImage()).includes('/latest.jpg'));
  assert.equal(await evaluate('document.documentElement.lang'), 'zh-CN');
  const replyCard = element('[data-request-id="read-1"]');
  const code = element('[data-request-id="read-1"] code.language-python');
  const expectedCode = "pose = observe_object('red cube')";
  await wait(`Boolean(${code}?.querySelector('.hljs-string'))`, 'highlighted Python inside model reply');
  assert.equal(await evaluate(`${code}.textContent.trim()`), expectedCode);
  assert(await evaluate(`${replyCard}.innerText.includes('先读取对象位置。') && ${replyCard}.innerText.includes('再检查抓取姿态。')`));
  await cdp('Browser.grantPermissions', {origin: base.origin, permissions: ['clipboardReadWrite', 'clipboardSanitizedWrite']});
  await cdp('Page.bringToFront');
  await cdp('Emulation.setFocusEmulationEnabled', {enabled: true});
  await wait('document.hasFocus()', 'clipboard target focus');
  await cdp('Runtime.evaluate', {
    expression: `${replyCard}.querySelector('[aria-label="复制代码"]').click()`, userGesture: true,
  });
  await wait(`${replyCard}.querySelector('[role="status"]')?.textContent === '已复制'`, 'copy confirmation');
  await wait(`navigator.clipboard.readText().then(text => text.trim() === ${JSON.stringify(expectedCode)})`, 'copy model Python');
  const rawReply = `Array.from(${replyCard}.querySelectorAll('summary')).find(summary => summary.textContent.trim() === '原始回复')`;
  assert.equal(await evaluate(`getComputedStyle(${rawReply}).listStyleType`), 'none');
  assert.equal(await evaluate(`getComputedStyle(${rawReply}, '::before').borderLeftWidth`), '5px');
  await evaluate(`${replyCard}.scrollIntoView({block:'center'}); ${rawReply}.click()`);
  const openingFence = '```python';
  await wait(`${rawReply}.parentElement.querySelector('pre')?.textContent.includes(${JSON.stringify(openingFence)})`, 'raw fenced reply remains available');
  await wait(`getComputedStyle(${rawReply}, '::before').transform !== 'none'`, 'one custom open marker');
  await screenshot('chinese-model-reply');
  await evaluate(`${rawReply}.click()`);
  await click('固定为 A');
  const pinnedA = await readyImage('/attachments/');
  assert(pinnedA.includes('/attachments/') && !pinnedA.includes('?rev='));
  const follow = `Array.from(document.querySelectorAll('label'))
    .find(label => label.textContent.trim() === '跟随最新')?.querySelector('input')`;
  await wait(`${follow}?.checked === true`, 'live following enabled');
  await evaluate(`${follow}.click()`);
  const reading = await evaluate(`(() => {
    const reader = ${entries};
    reader.scrollTop = Math.min(150, (reader.scrollHeight - reader.clientHeight) / 3);
    return reader.scrollTop;
  })()`);
  assert(reading > 10, 'Fixture timeline is scrollable.');
  await request('/fixture/advance', 'POST');
  await wait(`Boolean(${element('[aria-label="跳到最新"]')})`, 'paused new content notice');
  assert.equal(await evaluate(`Boolean(${element('[data-request-id="new-live-content"]')})`), false);
  assert(Math.abs(await evaluate(`${entries}.scrollTop`) - reading) <= 4);
  assert.equal(await readyImage('/attachments/'), pinnedA);
  await click('跳到最新');
  await wait(`Boolean(${element('[data-request-id="new-live-content"]')})`, 'new content after jump');
  await wait(`${entries}.scrollHeight - ${entries}.clientHeight - ${entries}.scrollTop < 6`, 'jump to latest');
  await click('跟随相机');
  assert((await readyImage()).includes('/latest.jpg'));
  await click('固定为 B');
  const pinnedB = await readyImage('/attachments/');
  assert(pinnedB.includes('/attachments/') && pinnedB !== pinnedA);
  await click('对比 A/B');
  await wait(`${figures}.length === 2`, 'comparison');
  assert.deepEqual(await evaluate(figures), [pinnedA, pinnedB]);
  await select(source, 'qwen');
  const displayed = await evaluate(`Array.from(document.querySelectorAll(${JSON.stringify(modelCards)}),
    card => ({source: card.dataset.timelineSource, purpose: card.dataset.timelinePurpose}))`);
  assert(displayed.length && displayed.every(card => card.source === 'qwen'));
  assert(displayed.some(card => card.purpose === 'coding'));
  assert(displayed.some(card => card.purpose === 'visual_differencing'));
  await select(source, 'all');
  assert(await evaluate(`Boolean(${element('[data-timeline-source="codex"]')})`));
  await request('/fixture/finish', 'POST');
  await wait(`${element('[aria-label="试次耗时"]')}?.textContent.includes('已完成')`, 'live fixture completed');
  assert.deepEqual(await evaluate(figures), [pinnedA, pinnedB]);
  await screenshot('comparison-after-complete');
  await click('最新画面');
  assert((await readyImage()).includes('/latest.jpg'));
  await click('播放录像');
  await wait(`${video}?.readyState >= 1`, 'explicit combined playback');

  await open(unrecordedId);
  assert((await readyImage()).includes('/latest.jpg'));
  assert.equal(await evaluate(`Boolean(${video})`), false);
  await open(slowId);
  await sleep(250);
  await select(attempt, replayId);
  await matched(replayId);
  await wait(finalCard, 'replay after leaving slow request', 60);
  await sleep(1500);
  assert.equal(await evaluate(`Boolean(${element('[data-request-id="stale-cross-attempt"]')})`), false);

  const result = {
    presentation: {locale: 'zh-CN', singleDisclosureMarker: true, highlightedReply: true, copiedPython: true},
    replay: {attemptId: replayId, ...counts, duration, combined, refreshed: true},
    layout: {pointerResized: true, keyboardResized: true, stackedAt420px: true},
    archive: {attemptId: archive.attemptId, legacyLink: true, clip},
    live: {pinnedA, pinnedB, comparisonSurvivedCompletion: true, pausedAndJumped: true, qwenPurposes: ['coding', 'visual_differencing']},
    fallback: {cameraWithoutVideo: true, lateResponseIsolated: true},
  };
  await writeFile(join(output, 'result.json'), JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify(result));
});
