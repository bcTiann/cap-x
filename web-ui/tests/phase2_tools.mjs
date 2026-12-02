// After building the frontend, serve the selected records with capx.web.preview
// on a dedicated loopback port. Both attempt IDs are the IDs served by the preview.
// Usage: node web-ui/tests/phase2_tools.mjs URL COMPLETED_ID FAILED_ID [OUTPUT_DIR]
import assert from 'node:assert/strict';
import {mkdir, mkdtemp, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import {waitFor, withChrome} from './chrome.mjs';

const [baseUrl, completedId, failedId, outputDirectory] = process.argv.slice(2);
assert(baseUrl && completedId && failedId && completedId !== failedId,
  'Provide a loopback URL and distinct completed and failed attempt IDs.');
const base = new URL(baseUrl);
assert.equal(base.hostname, '127.0.0.1');
assert.equal(base.protocol, 'http:');
const output = outputDirectory ? resolve(outputDirectory) : await mkdtemp(join(tmpdir(), 'capx-phase2-preview.'));
await mkdir(output, {recursive: true});
const chromePath = process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

async function request(path) {
  const response = await fetch(new URL(path, base), {signal: AbortSignal.timeout(15000)});
  assert.equal(response.status, 200, path);
  return response.json();
}

async function readAttempt(id) {
  const path = '/api/attempts/' + encodeURIComponent(id);
  const metadata = await request(path);
  const steps = new Map();
  let after = -1;
  let results;
  while (true) {
    const page = await request(path + '/events?after=' + after);
    if (!page.events.length) break;
    for (const event of page.events) {
      assert.equal(event.attemptId, id);
      if (event.kind === 'tool.step') {
        const step = event.data;
        assert(step.step_id, 'A new tool step requires stable identity.');
        for (const image of step.images) {
          const attachmentRoot = '/media/' + encodeURIComponent(id) + '/attachments/';
          assert(image.startsWith(attachmentRoot));
          assert.match(image.slice(attachmentRoot.length), /^[a-f0-9]{64}\.(jpg|png)$/);
        }
        steps.set(step.step_id, step);
      }
      if (event.kind === 'metrics.recorded') results = event.data.metrics;
    }
    assert(page.next > after, 'Event cursor must advance.');
    after = page.next;
  }
  return {metadata, steps: [...steps.values()], results};
}

const completed = await readAttempt(completedId);
const failed = await readAttempt(failedId);
assert.equal(completed.metadata.state, 'complete');
assert.equal(completed.metadata.task, 'cube-stack');
assert(completed.results?.some(metric => metric.key === 'reward'));
const inspected = completed.steps.find(step => step.status === 'succeeded' && step.images.length && step.details);
const reportedError = failed.steps.find(step => step.status === 'error' || step.status === 'rejected');
assert(inspected, 'The completed stack needs a successful tool step with image and details.');
assert(reportedError, 'The failed case needs an errored or rejected tool step.');

await withChrome({chromePath, output}, async ({cdp, evaluate, screenshot}) => {
  async function openAttempt(id) {
    const url = new URL(base);
    url.searchParams.set('attempt', id);
    await cdp('Page.navigate', {url: url.href});
    await waitFor(() => evaluate(`document.querySelector('[aria-label="Experiment attempt"]')?.value ===
      ${JSON.stringify(id)}`), 'selected attempt ' + id);
  }
  const cardFor = step => `Array.from(document.querySelectorAll('[data-step-id]'))
      .find(element => element.dataset.stepId === ${JSON.stringify(step.step_id)})`;
  async function showDetails(step) {
    const card = cardFor(step);
    await waitFor(() => evaluate(`${card}?.dataset.toolStatus === ${JSON.stringify(step.status)}`), step.tool_name);
    const button = `Array.from(${card}?.closest('article')?.querySelectorAll('button') ?? []).find(
      button => button.textContent.includes('Execution Details'))`;
    await evaluate(`(() => { const control = ${button}; control.setAttribute('data-tested-details', 'true');
      control.click(); })()`);
    await waitFor(async () => !(await evaluate(`Boolean(${card})`)), 'collapsed tool details');
    await evaluate(`document.querySelector('[data-tested-details="true"]').click()`);
    await waitFor(() => evaluate(`Boolean(${card})`), 'expanded tool details');
    const visible = await evaluate(`(() => {
      const card = ${card};
      card.querySelector('details summary')?.click();
      card.scrollIntoView({block: 'start'});
      return {text: card.textContent, count: Array.from(document.querySelectorAll('[data-step-id]'))
          .filter(element => element.dataset.stepId === card.dataset.stepId).length,
        details: card.querySelector('details[open] pre')?.textContent};
    })()`);
    assert.equal(visible.count, 1, 'Tool updates should replace the existing card.');
    assert(visible.text.includes(step.tool_name));
    if (step.details && Object.keys(step.details).length) assert.deepEqual(JSON.parse(visible.details), step.details);
  }

  await openAttempt(completedId);
  await showDetails(inspected);
  const images = await waitFor(() => evaluate(`(() => {
    const images = [...(${cardFor(inspected)}?.querySelectorAll('img') ?? [])];
    return images.length && images.every(img => img.complete && img.naturalWidth > 0)
      && images.map(img => img.getAttribute('src')); })()`), 'tool attachments');
  assert.deepEqual(images, inspected.images);
  const recordingButton = `Array.from(document.querySelectorAll('button'))
    .find(button => button.textContent === 'Play recording')`;
  await waitFor(() => evaluate(`Boolean(document.querySelector('video') || ${recordingButton})`),
    'recording control after event pagination');
  await evaluate(`${recordingButton}?.click()`);
  await waitFor(() => evaluate('document.querySelector("video")?.readyState >= 1'), 'combined recording');
  await evaluate('document.querySelector("video").play()');
  const videoTime = await waitFor(() => evaluate(`(() => {
    const video = document.querySelector('video');
    return video.readyState >= 2 && video.currentTime > Math.min(0.2, video.duration / 2) && video.currentTime;
  })()`), 'recording playback');
  await evaluate('document.querySelector("video").pause()');
  await screenshot('stack-tool-inputs');
  await evaluate(`${cardFor(inspected)}.querySelector('details[open] summary')?.click()`);
  await screenshot('stack-tool');

  await openAttempt(failedId);
  await showDetails(reportedError);
  assert.equal(await evaluate(`Boolean(${cardFor(inspected)})`), false);
  await screenshot('failed-tool');
  const result = {
    completed: {attemptId: completedId, tool: inspected.tool_name, status: inspected.status,
      block: inspected.block_id, images, videoTime},
    failed: {attemptId: failedId, tool: reportedError.tool_name, status: reportedError.status,
      block: reportedError.block_id},
  };
  await writeFile(join(output, 'result.json'), JSON.stringify(result, null, 2) + '\n');
  console.log(JSON.stringify({output, ...result}));
});
