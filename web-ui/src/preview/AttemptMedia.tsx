import { useMemo, useState } from 'react';
import { ImageViewer } from '../components/ImageViewer';
import { savedFrame, selectMedia } from './mediaSelection';
import type { MediaFrame, MediaMode, MediaVideo, PinnedFrames } from './mediaSelection';

export type { MediaFrame, MediaVideo } from './mediaSelection';

type AttemptMediaProps = {
  attemptId: string;
  frames: MediaFrame[];
  videos: MediaVideo[];
  terminal: boolean;
  live: boolean;
  eventsLoaded: boolean;
};

const mediaURL = (id: string, asset: string) =>
  '/media/' + encodeURIComponent(id) + '/' + asset.split('/').map(encodeURIComponent).join('/');
const control = 'rounded border border-surface-border bg-surface-raised px-2 py-1 text-sm text-accent';
const dropdown = 'max-w-full rounded border border-surface-border bg-surface-raised px-2 py-1 text-sm';
const cameraName = (source?: string) => source === 'wrist' ? '腕部相机' : '仿真相机';

export function AttemptMedia({attemptId, frames, videos, terminal, live, eventsLoaded}: AttemptMediaProps) {
  const [mode, setMode] = useState<MediaMode>('auto');
  const [pins, setPins] = useState<PinnedFrames>({});
  const [unavailable, setUnavailable] = useState<Set<string>>(new Set());
  const follow = frames.findLast(frame => frame.live !== false) ?? frames.at(-1);
  const observations = useMemo(() => {
    const byAsset = new Map<string, MediaFrame>();
    for (const frame of frames) {
      const saved = savedFrame(frame);
      if (saved) byAsset.set(saved.asset, saved);
    }
    return [...byAsset.values()];
  }, [frames]);
  const availableVideos = videos.filter(video => !unavailable.has(video.asset));
  const combined = availableVideos.findLast(video => video.turn == null && video.sourceId === 'simulation')
    ?? availableVideos.findLast(video => video.turn == null);
  const clips = availableVideos.filter(video => video.turn != null);
  const view = selectMedia(mode, terminal, follow, combined, clips, pins);

  const selectedSnapshot = view.kind === 'frame' ? savedFrame(view.frame) : undefined;
  const selectFrame = (asset: string) => {
    const frame = observations.find(item => item.asset === asset);
    setMode(frame ? {snapshot: frame} : terminal ? 'camera' : 'auto');
  };

  function pin(slot: 'a' | 'b') {
    if (!selectedSnapshot) return;
    setPins(previous => ({...previous, [slot]: selectedSnapshot}));
    setMode(slot);
  }

  function image(frame: MediaFrame, label: string) {
    const url = mediaURL(attemptId, frame.asset);
    return <ImageViewer src={frame.live === false ? url : url + '?rev=' + frame.seq} alt={label}/>;
  }

  return <aside aria-label="相机与录像" className="min-w-0 flex-1 overflow-y-auto p-3 md:p-4"
      data-media-view={view.kind} data-media-mode={typeof mode === 'string' ? mode : ('clip' in mode ? 'clip' : 'snapshot')}>
    <h2 className="mb-3 font-semibold">相机与录像</h2>
    <div className="mb-3 flex flex-wrap items-center gap-2">
      {follow && <button className={control} onClick={() => setMode(terminal ? 'camera' : 'auto')}
        aria-pressed={view.kind === 'frame' && view.frame === follow}>
        {terminal ? '最新画面' : '跟随相机'}
      </button>}
      {combined && <button className={control} onClick={() => setMode('recording')}
        aria-pressed={view.kind === 'video' && view.video === combined}>播放录像</button>}
      {observations.length > 0 && <select aria-label="已保存的观察图" className={dropdown}
        value={typeof mode === 'object' && 'snapshot' in mode ? mode.snapshot.asset : ''}
        onChange={e => selectFrame(e.target.value)}>
        <option value="">已保存的观察图</option>
        {observations.map((frame, index) => <option key={frame.asset} value={frame.asset}>
          {frame.label ?? (frame.round == null ? `观察图 ${index + 1}` : `第 ${frame.round} 轮`)}
        </option>)}
      </select>}
      {clips.length > 0 && <select aria-label="分轮录像" className={dropdown}
        value={view.kind === 'video' && view.video.turn != null ? view.video.asset : ''}
        onChange={e => setMode(e.target.value ? {clip: e.target.value} : 'auto')}>
        <option value="">分轮录像</option>
        {clips.map(clip => <option key={clip.asset} value={clip.asset}>
          第 {clip.turn} 轮{clip.sourceId ? ' · ' + cameraName(clip.sourceId) : ''}
        </option>)}
      </select>}
    </div>

    {view.kind === 'video' && <video key={view.video.asset} className="w-full"
      controls src={mediaURL(attemptId, view.video.asset)}
      onError={() => setUnavailable(previous => new Set([...previous, view.video.asset]))}/>}
    {view.kind === 'frame' && image(view.frame, view.frame.live === false
      ? view.frame.label ?? '已保存的观察图' : cameraName(view.frame.sourceId))}
    {view.kind === 'compare' && <div className="grid grid-cols-2 gap-2">
      <figure aria-label="观察图 A"><figcaption>A</figcaption>{image(view.a, '已固定的观察图 A')}</figure>
      <figure aria-label="观察图 B"><figcaption>B</figcaption>{image(view.b, '已固定的观察图 B')}</figure>
    </div>}
    {view.kind === 'empty' && <p role="status" className="text-text-secondary">
      {live ? '正在等待相机画面。' : eventsLoaded ? '暂无相机画面或录像。' : '正在加载已保存的媒体…'}
    </p>}
    {unavailable.size > 0 && view.kind !== 'video' && <p role="status" className="mt-2 text-text-secondary">
      录像暂时无法播放。
    </p>}

    {(selectedSnapshot || pins.a || pins.b) && <div className="mt-3 flex flex-wrap gap-2">
      {selectedSnapshot && <>
        <button className={control} onClick={() => pin('a')}>固定为 A</button>
        <button className={control} onClick={() => pin('b')}>固定为 B</button>
      </>}
      {pins.a && <button className={control} aria-pressed={mode === 'a'} onClick={() => setMode('a')}>查看 A</button>}
      {pins.b && <button className={control} aria-pressed={mode === 'b'} onClick={() => setMode('b')}>查看 B</button>}
      {pins.a && pins.b && <button className={control} aria-pressed={mode === 'compare'}
        onClick={() => setMode('compare')}>对比 A/B</button>}
    </div>}
  </aside>;
}
