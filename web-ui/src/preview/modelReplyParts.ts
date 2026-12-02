type ModelReplyPart =
  | { kind: 'prose'; text: string }
  | { kind: 'code'; code: string; language: string };

export function modelReplyParts(content: string): ModelReplyPart[] {
  const parts: ModelReplyPart[] = [];
  let proseStart = 0;
  let opening: { index: number; codeStart: number; fence: string; language: string } | undefined;

  for (const match of content.matchAll(/^ {0,3}(`{3,}|~{3,})([^\r\n]*)(?:\r?\n|$)/gm)) {
    const [line, fence, info] = match;
    if (!opening) {
      if (fence[0] === '`' && info.includes('`')) continue;
      const tag = info.trim().split(/\s+/, 1)[0].toLowerCase();
      opening = {
        index: match.index, codeStart: match.index + line.length, fence,
        language: /^[\w.+-]+$/.test(tag) ? tag : '',
      };
      continue;
    }
    if (fence[0] !== opening.fence[0] || fence.length < opening.fence.length || info.trim()) continue;

    if (proseStart < opening.index) {
      parts.push({ kind: 'prose', text: content.slice(proseStart, opening.index) });
    }
    const code = content.slice(opening.codeStart, match.index).replace(/\r?\n$/, '');
    parts.push({ kind: 'code', code, language: opening.language });
    proseStart = match.index + line.length;
    opening = undefined;
  }

  // A still-streaming or unmatched fence stays in the visible response.
  if (proseStart < content.length) parts.push({ kind: 'prose', text: content.slice(proseStart) });
  return parts;
}
