export type MediaFrame = {
  seq: number;
  asset: string;
  sourceId?: string;
  snapshot?: string;
  label?: string;
  round?: number | null;
  live?: boolean;
};

export type MediaVideo = {
  seq: number;
  asset: string;
  turn?: number | null;
  sourceId?: string;
};

export type MediaMode = 'auto' | 'camera' | 'recording' | 'compare' | 'a' | 'b'
  | {snapshot: MediaFrame} | {clip: string};

export type PinnedFrames = {a?: MediaFrame; b?: MediaFrame};

export function savedFrame(frame: MediaFrame): MediaFrame | undefined {
  const asset = frame.snapshot || (frame.live === false ? frame.asset : undefined);
  if (!asset || asset.startsWith('/') || /^[a-z][a-z0-9+.-]*:/i.test(asset) || /[\\\0]/.test(asset)
      || asset.split('/').some(part => part === '..' || part === 'latest.jpg')) return undefined;
  return {...frame, asset, live: false, snapshot: undefined};
}

export function selectMedia(
  mode: MediaMode,
  terminal: boolean,
  latest: MediaFrame | undefined,
  combined: MediaVideo | undefined,
  clips: MediaVideo[],
  pins: PinnedFrames,
) {
  if (mode === 'compare' && pins.a && pins.b) return {kind: 'compare', a: pins.a, b: pins.b} as const;
  if (mode === 'a' || mode === 'b') {
    const frame = pins[mode];
    if (frame) return {kind: 'frame', frame} as const;
  }
  if (typeof mode === 'object') {
    if ('snapshot' in mode) return {kind: 'frame', frame: mode.snapshot} as const;
    const clip = clips.find(video => video.asset === mode.clip);
    if (clip) return {kind: 'video', video: clip} as const;
  }
  if (combined && (mode === 'recording' || (mode === 'auto' && terminal) || !latest)) {
    return {kind: 'video', video: combined} as const;
  }
  if (latest) return {kind: 'frame', frame: latest} as const;
  return clips.length ? {kind: 'video', video: clips[0]} as const : {kind: 'empty'} as const;
}
