import assert from 'node:assert/strict';
import test from 'node:test';
import { modelReplyParts } from '../src/preview/modelReplyParts.ts';

test('keeps prose around mixed fenced replies and collects exact code for copying', () => {
  const content = [
    '先检查位置。', '```Python', 'pose = observe_object("red cube")', '```',
    '读取返回值。', '~~~json', '{"target": "cube"}', '~~~', '完成。',
  ].join('\n');
  assert.deepEqual(modelReplyParts(content), [
    {kind: 'prose', text: '先检查位置。\n'},
    {kind: 'code', language: 'python', code: 'pose = observe_object("red cube")'},
    {kind: 'prose', text: '读取返回值。\n'},
    {kind: 'code', language: 'json', code: '{"target": "cube"}'},
    {kind: 'prose', text: '完成。'},
  ]);
});

test('handles CRLF and only closes with a matching fence of sufficient length', () => {
  const content = ['````python title', 'if ready:', '    print("```")', '```', '  `````  '].join('\r\n');
  assert.deepEqual(modelReplyParts(content), [
    {kind: 'code', language: 'python', code: 'if ready:\r\n    print("```")\r\n```'},
  ]);
});

test('keeps unfinished streaming fences and ordinary replies as visible text', () => {
  for (const content of ['`inline` followed by prose', '尚未结束\n```python\nprint(1)', 'finish <em>literal</em>']) {
    assert.deepEqual(modelReplyParts(content), [{kind: 'prose', text: content}]);
  }
});

test('preserves unlabeled code and filters unsafe language tags', () => {
  const content = ['```', '<img src=x>', '', '```', '~~~bad<html', '<script>', '~~~'].join('\n');
  assert.deepEqual(modelReplyParts(content), [
    {kind: 'code', language: '', code: '<img src=x>\n'},
    {kind: 'code', language: '', code: '<script>'},
  ]);
});
