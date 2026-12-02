// Run through phase4_official.py for fixed local model and environment fixtures.
// For an existing dedicated test server: node phase4_official.mjs --inspect URL [OUTPUT_DIR].
import assert from 'node:assert/strict';
import {mkdir, mkdtemp, readFile, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {waitFor, withChrome} from './chrome.mjs';

const [mode, inspectorUrl, inspectorOutput] = process.argv.slice(2);
const inspecting = mode === '--inspect';
const config = inspecting ? {
  baseUrl: inspectorUrl,
  chromePath: process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  output: inspectorOutput ? resolve(inspectorOutput) : await mkdtemp(join(tmpdir(), 'capx-phase4-inspection.')),
} : JSON.parse(await readFile(mode, 'utf8'));
const {baseUrl, chromePath, output} = config;
const base = new URL(baseUrl);
assert.equal(base.hostname, '127.0.0.1');
assert.equal(base.protocol, 'http:');
await mkdir(output, {recursive: true});

async function request(path, method = 'GET') {
  const response = await fetch(new URL(path, base), {method, signal: AbortSignal.timeout(15000)});
  assert.equal(response.status, 200, path);
  return response.json();
}

await withChrome({chromePath, output}, async ({cdp, evaluate, screenshot}) => {
  const wait = (expression, label, seconds, browserSession) =>
    waitFor(() => evaluate(expression, browserSession), label, seconds);
  const configSelector = 'select[aria-label="Trial configuration"]';
  const stateText = 'document.querySelector(\'[aria-label="Trial connection status"]\')?.textContent.trim()';
  const image = 'document.querySelector(\'[aria-label="2D camera"] img\')';
  const imageReady = `${image}?.complete && ${image}.naturalWidth > 0`;
  const stream = "document.querySelector('[role=log]')?.textContent";
  const outcome = 'document.querySelector(\'[aria-label="Trial outcome"]\')?.textContent';
  const setting = label => `Array.from(document.querySelectorAll('label'))
     .find(label => label.textContent.trim() === ${JSON.stringify(label)})?.querySelector('input')`;

  async function click(title) {
    const target = `Array.from(document.querySelectorAll('button')).find(button => !button.disabled &&
      (button.textContent.trim() === ${JSON.stringify(title)} || button.getAttribute('aria-label') === ${JSON.stringify(title)}))`;
    await wait(`Boolean(${target})`, 'button ' + title);
    await evaluate(`${target}.click()`);
  }
  async function fill(selector, value) {
    await evaluate(`(() => {
      const input = document.querySelector(${JSON.stringify(selector)});
      const base = input instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
      Object.getOwnPropertyDescriptor(base, 'value').set.call(input, ${JSON.stringify(value)});
      input.dispatchEvent(new Event('input', {bubbles: true}));
    })()`);
  }
  function info() {
    return request('/api/active-session');
  }
  async function waitState(state, browserSession) {
    return wait(`${stateText} === ${JSON.stringify(state)}`, state, 25, browserSession);
  }
  async function reload() {
    await cdp('Page.reload', {ignoreCache: true});
    await wait('performance.getEntriesByType("navigation")[0]?.type === "reload"', 'page reload');
  }
  async function save(result) {
    await writeFile(join(output, 'result.json'), JSON.stringify(result, null, 2) + '\n');
    console.log(JSON.stringify({output, ...result}));
  }

  if (inspecting) {
    await cdp('Page.navigate', {url: base.href});
    await wait(`Boolean(${stateText})`, 'official UI ready', 60);
    const display = await wait(`(${imageReady}) ? 'camera' :
      document.querySelector('iframe[title="Viser 3D Visualization"]') ? 'viser' : false`,
      'real visualization', 90);
    const session = await info();
    await screenshot('official-visualization');
    await save({session, display, status: await evaluate(stateText)});
    return;
  }

  await cdp('Page.enable');
  await cdp('Page.addScriptToEvaluateOnNewDocument', {source: `(() => {
    const OriginalSocket = window.WebSocket;
    window.__trialSockets = [];
    window.WebSocket = class extends OriginalSocket {
      constructor(...args) {
        super(...args);
        if (this.url.includes('/ws/')) {
          window.__trialSockets.push(this);
          if (window.__blockTrialSockets) this.close(4010, "isolated browser fixture");
        }
      }
    };
  })()`});
  await cdp('Page.navigate', {url: base.href});
  await wait(`${stream}?.includes('fixture-first')`, 'initial streaming content', 45);
  await wait(imageReady, 'live camera without Viser');
  await wait("document.querySelector('[aria-label=\"Camera status\"]')?.textContent === 'Live'", 'live camera status');
  const initialCamera = await evaluate(`${image}.getAttribute('src')`);
  assert.equal(await evaluate("document.querySelector('iframe[title=\"Viser 3D Visualization\"]')"), null);
  const first = await info();
  assert(first.session_id);
  assert.equal(first.settings.model, 'fixture/auto-cli');
  assert.equal(first.settings.temperature, 0.5);
  assert.equal(first.settings.execution_timeout, 13);
  assert.equal(first.settings.server_url, config.modelUrl);
  assert(!JSON.stringify(first).includes('fixture-backend-only-key'));

  await click('Settings');
  const pause = setting('Pause each turn for feedback');
  assert.equal(await evaluate(`${pause}?.checked`), false);
  await evaluate(`${pause}.click()`);
  await waitFor(async () => (await info()).settings.await_user_input_each_turn === true, 'pause setting delivered');
  await click('Close settings');

  await wait('window.__trialSockets?.at(-1)?.readyState === WebSocket.OPEN', 'initial monitored socket');
  await evaluate('window.__trialSockets.at(-1).close(4000, "reconnect fixture")');
  await wait(`window.__trialSockets.some(ws => ws.readyState === WebSocket.OPEN && new URL(ws.url).searchParams.has('after'))`,
    'cursor reconnect');
  assert.equal(await evaluate(`(${stream}.match(/fixture-first/g) || []).length`), 1);
  await request('/_fixture/initial', 'POST');
  await waitState('Awaiting feedback');
  const updatedCamera = await wait(`(() => {
    const source = ${image}?.getAttribute('src');
    return ${imageReady} && source !== ${JSON.stringify(initialCamera)} && source;
  })()`, 'updated camera after execution');
  await screenshot('automatic-paused-camera');

  const {targetId} = await cdp('Target.createTarget', {url: base.href});
  const {sessionId} = await cdp('Target.attachToTarget', {targetId, flatten: true});
  await waitState('Awaiting feedback', sessionId);
  await wait(imageReady, 'second tab restores camera', 25, sessionId);
  const second = await info();
  assert.equal(second.session_id, first.session_id);
  assert.equal((await request('/_fixture/proof')).starts.length, 1);
  await cdp('Target.closeTarget', {targetId});
  await reload();
  await waitState('Awaiting feedback');
  await wait(imageReady, 'refresh restores recorded camera state');
  assert.equal((await info()).session_id, first.session_id);
  assert.equal(await evaluate(`${image}.getAttribute('src')`), updatedCamera);

  await click('Continue');
  await wait(`${stream}?.includes('fixture-second') && ${stateText} === 'Awaiting feedback'`,
    'continued into second paused block');
  await fill('textarea', 'browser feedback accepted');
  await click('Send');
  await wait(`${outcome}?.includes('Task not completed') && ${outcome}?.includes('Model decision: FINISH')
    && ${outcome}?.includes('Reward: 0')`, 'real task result distinct from model decision');
  await wait("document.querySelector('[aria-label=\"Camera status\"]')?.textContent === 'Last frame'", 'terminal camera status');
  await screenshot('result');
  await reload();
  await wait(`${outcome}?.includes('Task not completed')`, 'recent completed result after refresh');
  assert.equal((await info()).session_id, first.session_id);
  assert.equal((await request('/_fixture/proof')).starts.length, 1);

  await fill('input[aria-label="Model"]', 'fixture/custom-manual');
  await click('Settings');
  await fill('#settings-temperature', '0');
  await fill('#settings-execution_timeout', '7');
  await evaluate(`${pause}.click()`);
  const vision = setting('Send camera frames to the model');
  assert.equal(await evaluate(`${vision}.checked`), true);
  await evaluate(`${vision}.click()`);
  await click('Close settings');
  await click('New Trial');
  await waitFor(async () => (await info()).settings?.model === 'fixture/custom-manual', 'manual session configured');
  const manual = await info();
  assert.notEqual(manual.session_id, first.session_id);
  assert.equal(manual.settings.execution_timeout, 7);
  assert.equal(manual.settings.temperature, 0);
  assert.equal(manual.settings.use_visual_feedback, false);
  assert.equal(manual.settings.await_user_input_each_turn, false);
  await wait(`${stream}?.includes('fixture-stop')`, 'manual code execution');
  await evaluate('window.__blockTrialSockets = true; window.__trialSockets.at(-1).close(4000, "REST fallback fixture")');
  await waitState('Reconnecting…');
  await click('Stop');
  await waitFor(async () => (await info()).state === 'stopped', 'REST stop settled');
  await waitState('Stopped');
  await waitFor(async () => await evaluate("Array.from(document.querySelectorAll('button')).some(button => button.textContent.trim()==='Start Trial')"),
    'stopped UI confirmed through REST');
  await screenshot('stop-rest-fallback');

  const proof = await request('/_fixture/proof');
  assert.deepEqual(proof.starts, [
    {config_path: config.startup, auto_start: true},
    {config_path: config.startup, expected_session_id: first.session_id, model: 'fixture/custom-manual',
      temperature: 0, execution_timeout: 7, use_visual_feedback: false, await_user_input_each_turn: false},
  ]);
  assert.deepEqual(proof.stops, [{session_id: manual.session_id}]);
  assert.equal(proof.calls[0].model, 'fixture/auto-cli');
  assert.equal(proof.calls[0].temperature, 0.5);
  assert.equal(proof.calls[0].max_tokens, 91);
  assert.equal(proof.calls[0].authorization, true);
  assert(proof.calls.some(call => call.operator_feedback));
  assert(proof.calls.every(call => call.path === '/v1/chat/completions'));
  const manualCall = proof.calls.find(call => call.model === 'fixture/custom-manual');
  assert.equal(manualCall?.temperature, 0);
  assert.equal(manualCall?.max_tokens, 91);
  assert(!JSON.stringify(proof).includes('fixture-backend-only-key'));

  await evaluate(`(() => {
    window.__blockTrialSockets = false;
    const field = document.querySelector(${JSON.stringify(configSelector)});
    field.value = ${JSON.stringify(config.viser)};
    field.dispatchEvent(new Event('change', {bubbles: true}));
  })()`);
  await wait(`document.querySelector(${JSON.stringify(configSelector)})?.value === ${JSON.stringify(config.viser)}`,
    'Viser fixture configuration');
  await click('Start Trial');
  await wait(`document.querySelector('iframe[title="Viser 3D Visualization"]')?.contentDocument?.body?.textContent.includes('Viser fixture view')`,
    'preserved Viser display');
  await screenshot('viser-proxy');
  await request('/_fixture/viser', 'POST');
  await waitState('Complete');
  await wait(`!document.querySelector('iframe[title="Viser 3D Visualization"]')`, 'terminal Viser iframe removed');
  await save({
    automatic: {sessionId: first.session_id, reconnectCursor: true, secondTab: true, restoredPause: true, camera: true},
    result: {taskCompleted: false, modelFinished: true, reward: 0, recovered: true, injected: true},
    manual: {sessionId: manual.session_id, edits: proof.starts[1], restStop: true},
    viser: {iframe: true, terminalRemoved: true},
  });
});
