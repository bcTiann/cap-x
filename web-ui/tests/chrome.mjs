import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {readFile, writeFile, open} from 'node:fs/promises';
import {join} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';

export async function waitFor(check, label, seconds = 30) {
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

export async function withChrome({chromePath, output}, scenario) {
  const profile = join(output, 'chrome-profile');
  const log = await open(join(output, 'chrome.log'), 'w');
  const chrome = spawn(chromePath, [
    '--headless', '--disable-gpu', '--disable-background-networking', '--no-first-run',
    '--no-default-browser-check', '--autoplay-policy=no-user-gesture-required',
    '--window-size=1360,960', '--remote-debugging-port=0', '--user-data-dir=' + profile, 'about:blank',
  ], {stdio: ['ignore', 'ignore', log.fd]});
  await log.close();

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
    function cdp(method, params = {}, sessionId) {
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
        socket.send(JSON.stringify({id, method, params, sessionId}));
      });
    }
    async function evaluate(expression, sessionId) {
      const reply = await cdp('Runtime.evaluate', {expression, returnByValue: true, awaitPromise: true}, sessionId);
      if (reply.exceptionDetails) {
        throw new Error(reply.exceptionDetails.exception?.description ?? reply.exceptionDetails.text);
      }
      return reply.result.value;
    }
    async function screenshot(name) {
      const {data} = await cdp('Page.captureScreenshot', {format: 'png'});
      await writeFile(join(output, name + '.png'), Buffer.from(data, 'base64'));
    }

    return await scenario({cdp, evaluate, screenshot});
  } finally {
    socket?.close();
    chrome.kill('SIGTERM');
  }
}
