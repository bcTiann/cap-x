import { CodeBlock } from '../components/CodeBlock';
import { modelReplyParts } from './modelReplyParts';

export function ModelReply({content}: {content: string}) {
  return <div className="mt-2 min-w-0 space-y-2">
    {modelReplyParts(content).map((part, index) => part.kind === 'code'
      ? <CodeBlock key={index} code={part.code} language={part.language} locale="zh-CN"/>
      : part.text.trim() && <p key={index} className="whitespace-pre-wrap break-words text-sm text-text-primary [overflow-wrap:anywhere]">
        {part.text}
      </p>)}
  </div>;
}
