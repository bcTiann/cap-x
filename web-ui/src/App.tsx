import { useState, useEffect, useRef, useCallback } from 'react';
import { useTrialState } from './hooks/useTrialState';
import { ConfigStartControl } from './components/ConfigStartControl';
import { ChatPanel } from './components/ChatPanel';
import { VisualizationPanel } from './components/VisualizationPanel';
import type { TrialSettings } from './types/messages';

const FALLBACK_CONFIG = 'env_configs/cube_stack/franka_robosuite_cube_stack.yaml';

type NumericKey = 'temperature' | 'execution_timeout' | 'max_tokens';
type Edits = Omit<TrialSettings, NumericKey> & Partial<Record<NumericKey, string>>;

const numericKeys: NumericKey[] = ['temperature', 'execution_timeout', 'max_tokens'];
const fields = [
  ['Server URL', 'server_url', 'text'],
  ['Temperature', 'temperature', 'number'],
  ['Execution timeout (s)', 'execution_timeout', 'number'],
  ['Maximum tokens', 'max_tokens', 'number'],
  ['Reasoning effort', 'reasoning_effort', 'text'],
  ['Vision model', 'visual_differencing_model', 'text'],
  ['Vision model server URL', 'visual_differencing_model_server_url', 'text'],
] as const;
const modelOptions = [
  'google/gemini-3.1-pro-preview', 'google/gemini-3.1-pro', 'google/gemini-2.5-flash-lite',
  'anthropic/claude-opus-4-5', 'anthropic/claude-sonnet-4', 'anthropic/claude-haiku-4-5',
  'openai/gpt-5.2', 'openai/gpt-5.1', 'openai/gpt-5.1-codex', 'openai/o4-mini', 'openai/o1',
  'deepseek/deepseek-v3-0324', 'deepseek/deepseek-r1-0528', 'qwen/qwen-235b-a22b',
  'moonshotai/kimi-k2-instruct',
];

function formOverrides(edits: Edits): TrialSettings {
  const {temperature, execution_timeout, max_tokens, ...settings} = edits;
  const overrides: TrialSettings = {...settings};
  const input = {temperature, execution_timeout, max_tokens};
  for (const key of numericKeys) {
    const text = input[key];
    if (text === undefined || text.trim() === '') continue;
    const value = Number(text);
    if (!Number.isFinite(value) || (key === 'temperature' ? value < 0 : !Number.isInteger(value) || value < 1)) {
      throw new Error('Enter a valid ' + key.replace(/_/g, ' ') + '.');
    }
    overrides[key] = value;
  }
  for (const key of ['model', 'server_url', 'reasoning_effort', 'visual_differencing_model',
    'visual_differencing_model_server_url'] as const) {
    const text = overrides[key];
    if (typeof text === 'string') {
      if (text.trim()) overrides[key] = text.trim();
      else if (key === 'visual_differencing_model' || key === 'visual_differencing_model_server_url') overrides[key] = null;
      else delete overrides[key];
    }
  }
  return overrides;
}

function App() {
  const trial = useTrialState();
  const [edits, setEdits] = useState<Edits>({});
  const [initializationError, setInitializationError] = useState('');
  const [formError, setFormError] = useState('');
  const [hasCheckedSession, setHasCheckedSession] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const changeEdit = <Key extends keyof Edits>(key: Key, value: Edits[Key]) =>
    setEdits(previous => ({...previous, [key]: value}));

  // Resizable panel
  const [splitPercent, setSplitPercent] = useState(60);
  const draggingRef = useRef(false);
  const containerRef = useRef<HTMLDivElement>(null);

  // Close settings popover when clicking outside
  const settingsRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    function handleClickOutside(e: MouseEvent) {
      if (settingsRef.current && !settingsRef.current.contains(e.target as Node)) {
        setShowSettings(false);
      }
    }
    if (showSettings) {
      document.addEventListener('mousedown', handleClickOutside);
      return () => document.removeEventListener('mousedown', handleClickOutside);
    }
  }, [showSettings]);

  const {attachSession, checkActiveSession, loadConfig, startTrial} = trial;
  useEffect(() => {
    const controller = new AbortController();
    const {signal} = controller;
    async function initialize() {
      try {
        const session = await checkActiveSession(signal);
        if (signal.aborted) return;
        if (session) {
          attachSession(session);
          return;
        }
        const response = await fetch('/api/default-config', {signal});
        if (!response.ok) throw new Error('Could not load the default configuration.');
        const data = await response.json();
        const configPath = data.default_config_path || data.config_path || FALLBACK_CONFIG;
        const loaded = await loadConfig(configPath, signal);
        if (loaded && data.auto_start === true && !signal.aborted) {
          await startTrial({config_path: configPath, auto_start: true}, signal);
        }
      } catch {
        if (!signal.aborted) setInitializationError('Could not reach the trial server.');
      } finally {
        if (!signal.aborted) setHasCheckedSession(true);
      }
    }
    void initialize();
    return () => controller.abort();
  }, [attachSession, checkActiveSession, loadConfig, startTrial]);

  const isBusy = ['loading_config', 'running', 'awaiting_user_input', 'stopping'].includes(trial.state);
  const isRunning = trial.state === 'running' || trial.state === 'awaiting_user_input';
  const awaitUserInput = edits.await_user_input_each_turn ?? trial.settings.await_user_input_each_turn ?? false;
  const connectLabel = trial.state === 'stopped' ? 'Stopped'
    : trial.state === 'complete' ? 'Complete'
    : trial.state === 'error' ? 'Error'
    : trial.state === 'stopping' ? 'Stopping…'
    : trial.connection === 'reconnecting' ? 'Reconnecting…'
    : trial.connection === 'connecting' ? 'Connecting…'
    : !trial.isConnected && trial.sessionId ? 'Disconnected'
    : trial.state === 'awaiting_user_input' ? 'Awaiting feedback'
    : trial.state === 'loading_config' ? 'Loading configuration'
    : isRunning ? 'Running' : 'Ready';

  async function chooseConfig(path: string) {
    const loaded = await loadConfig(path);
    if (loaded) {
      setEdits({});
      setFormError('');
      setInitializationError('');
    }
    return loaded;
  }

  async function startConfiguredTrial() {
    if (!trial.configPath) return;
    setFormError('');
    try {
      if (await startTrial({config_path: trial.configPath, ...formOverrides(edits)})) setEdits({});
    } catch (error) {
      setFormError(error instanceof Error ? error.message : 'Check the trial settings.');
    }
  }

  // Drag handler for resizable split
  const [isDragging, setIsDragging] = useState(false);
  const handleMouseDown = useCallback((e: React.MouseEvent) => {
    e.preventDefault();
    draggingRef.current = true;
    setIsDragging(true);
    document.body.style.cursor = 'col-resize';
    document.body.style.userSelect = 'none';

    const handleMouseMove = (e: MouseEvent) => {
      if (!draggingRef.current || !containerRef.current) return;
      e.preventDefault();
      const rect = containerRef.current.getBoundingClientRect();
      const pct = ((e.clientX - rect.left) / rect.width) * 100;
      setSplitPercent(Math.min(70, Math.max(30, pct)));
    };

    const handleMouseUp = () => {
      draggingRef.current = false;
      setIsDragging(false);
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
      document.removeEventListener('mousemove', handleMouseMove);
      document.removeEventListener('mouseup', handleMouseUp);
    };

    document.addEventListener('mousemove', handleMouseMove);
    document.addEventListener('mouseup', handleMouseUp);
  }, []);

  if (!hasCheckedSession) {
    return (
      <div className="h-full flex items-center justify-center bg-surface">
        <div className="flex flex-col items-center gap-4">
          <div className="w-8 h-8 border-2 border-accent/30 border-t-accent rounded-full animate-spin" />
          <span className="text-sm font-medium text-text-secondary tracking-wide">Initializing</span>
        </div>
      </div>
    );
  }

  return (
    <div className="h-full flex flex-col bg-surface">
      {/* Header */}
      <header className="flex-shrink-0 bg-surface-raised border-b border-surface-border header-glow">
        <div className="flex items-center h-16 px-6 gap-4">
          {/* Logo */}
          <div className="flex items-center gap-2.5 flex-shrink-0">
            <img src="/capx_logo.svg" alt="CaP-X" className="w-7 h-7" />
            <h1 className="text-base font-bold font-display text-text-primary tracking-widest uppercase">CaP-X</h1>
          </div>

          {/* Divider */}
          <div className="h-8 w-px bg-surface-border flex-shrink-0" />

          {/* Config + Start Control (center) */}
          <div className="flex-1 flex justify-center">
            <ConfigStartControl
              state={trial.state}
              configPath={trial.configPath}
              error={formError || initializationError || trial.error}
              loadConfig={chooseConfig}
              startTrial={startConfiguredTrial}
              stopTrial={trial.stopTrial}
              canStop={Boolean(trial.sessionId)}
              reset={trial.reset}
            />
          </div>

          {/* Right side: model selector + status + settings */}
          <div className="flex items-center gap-3 flex-shrink-0">
            <input
              aria-label="Model" list="model-options"
              value={edits.model ?? trial.settings.model ?? ''}
              placeholder="Model from configuration"
              onChange={event => changeEdit('model', event.target.value)}
              disabled={isBusy}
              className="w-48 px-3 py-1.5 bg-surface-sunken border border-surface-border rounded-md text-xs text-text-primary disabled:opacity-40"
            />
            <datalist id="model-options">
              {modelOptions.map(name => <option key={name} value={name}/>)}
            </datalist>

            {/* Status indicator */}
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-md bg-surface-overlay border border-surface-border">
              <div className={`w-1.5 h-1.5 rounded-full ${
                trial.isConnected
                  ? isRunning
                    ? 'bg-accent animate-pulse'
                    : 'bg-nv-green'
                  : 'bg-text-tertiary'
              }`} />
              <span role="status" aria-label="Trial connection status"
                className="text-xs text-text-secondary font-display font-medium tracking-wide">
                {connectLabel}
              </span>
              {isRunning && <div className="w-12 h-0.5 rounded-full bg-accent/30 overflow-hidden"><div className="h-full w-1/2 bg-accent rounded-full animate-[slideIn_1s_ease-in-out_infinite_alternate]" /></div>}
            </div>

            {/* Settings Gear */}
            <div className="relative" ref={settingsRef}>
            <button
              onClick={() => setShowSettings(!showSettings)}
              className={`p-2.5 rounded-md transition-all duration-150 ${
                showSettings
                  ? 'bg-surface-overlay text-accent border border-accent/20'
                  : 'text-text-tertiary hover:text-text-primary hover:bg-surface-overlay border border-transparent'
              }`}
              title="Settings"
              aria-label="Settings"
            >
              <svg className="w-4.5 h-4.5" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth={1.5}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M10.325 4.317c.426-1.756 2.924-1.756 3.35 0a1.724 1.724 0 002.573 1.066c1.543-.94 3.31.826 2.37 2.37a1.724 1.724 0 001.065 2.572c1.756.426 1.756 2.924 0 3.35a1.724 1.724 0 00-1.066 2.573c.94 1.543-.826 3.31-2.37 2.37a1.724 1.724 0 00-2.572 1.065c-.426 1.756-2.924 1.756-3.35 0a1.724 1.724 0 00-2.573-1.066c-1.543.94-3.31-.826-2.37-2.37a1.724 1.724 0 00-1.065-2.572c-1.756-.426-1.756-2.924 0-3.35a1.724 1.724 0 001.066-2.573c-.94-1.543.826-3.31 2.37-2.37.996.608 2.296.07 2.572-1.065z" />
                <path strokeLinecap="round" strokeLinejoin="round" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
              </svg>
            </button>

            {/* Settings Popover */}
            {showSettings && (
              <div className="absolute right-0 top-full mt-2 w-[calc(100vw-2rem)] sm:w-96 bg-surface-raised rounded-lg shadow-2xl border border-surface-border-light z-50 animate-scale-in">
                <div className="px-5 py-3.5 border-b border-surface-border flex items-center justify-between">
                  <h3 className="text-sm font-bold font-display text-text-primary tracking-wide">Settings</h3>
                  <button
                    onClick={() => setShowSettings(false)}
                    className="p-2 text-text-tertiary hover:text-text-primary rounded transition-colors"
                    aria-label="Close settings"
                  >
                    <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                    </svg>
                  </button>
                </div>
                <div className="max-h-[65dvh] overflow-y-auto p-5 space-y-4">
                  {fields.map(([label, key, type]) => <div key={key}>
                    <label htmlFor={'settings-' + key} className="block text-xs text-text-secondary mb-1.5">
                      {label}
                    </label>
                    <input
                      id={'settings-' + key}
                      type={type}
                      value={edits[key] ?? trial.settings[key] ?? ''}
                      onChange={event => changeEdit(key, event.target.value)}
                      disabled={isBusy}
                      min={type === 'number' ? (key === 'temperature' ? 0 : 1) : undefined}
                      step={key === 'temperature' ? 'any' : 1}
                      className="w-full px-3 py-2 bg-surface-sunken border border-surface-border rounded-md text-sm text-text-primary font-mono disabled:opacity-40"
                    />
                  </div>)}
                  {([
                    ['Send camera frames to the model', 'use_visual_feedback'],
                    ['Compare images with a vision model', 'use_img_differencing'],
                  ] as const).map(([label, key]) => <label className="flex items-center gap-2 text-sm" key={key}>
                    <input type="checkbox" checked={edits[key] ?? trial.settings[key] ?? false}
                      disabled={isBusy} onChange={event => changeEdit(key, event.target.checked)}/>
                    {label}
                  </label>)}
                  <label className="flex items-center gap-2 text-sm">
                    <input type="checkbox" checked={awaitUserInput}
                      disabled={isBusy && (!isRunning || !trial.isConnected)}
                      onChange={event => {
                        const paused = event.target.checked;
                        if (isRunning) trial.updateSettings(paused);
                        else changeEdit('await_user_input_each_turn', paused);
                      }}/>
                    Pause each turn for feedback
                  </label>
                </div>
              </div>
            )}
          </div>
          </div>
        </div>
      </header>

      {/* Main Content — Resizable Split */}
      <main ref={containerRef} className="flex-1 flex overflow-hidden relative">
        {/* Overlay to capture mouse during drag */}
        {isDragging && <div className="absolute inset-0 z-20" />}

        {/* Left Panel - Chat */}
        <div
          className="flex flex-col bg-surface overflow-hidden"
          style={{ width: `${splitPercent}%` }}
        >
          <ChatPanel
            messages={trial.messages}
            state={trial.state}
            onSendMessage={trial.injectPrompt}
            onResume={trial.resumeTrial}
            connected={trial.isConnected}
            taskPrompt={trial.taskPrompt}
          />
        </div>

        {/* Draggable Divider */}
        <div
          className={`flex-shrink-0 w-0.5 cursor-col-resize relative group z-30 transition-colors duration-150 ${
            isDragging ? 'bg-accent gold-rule' : 'bg-surface-border hover:bg-accent/50'
          }`}
          onMouseDown={handleMouseDown}
        >
          {/* Wider invisible hit target */}
          <div className="absolute inset-y-0 -left-2 -right-2" />
          {/* Visual grip indicator */}
          <div className={`absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-3 h-8 rounded-full flex items-center justify-center transition-all ${
            isDragging ? 'bg-accent/20' : 'bg-transparent group-hover:bg-surface-overlay'
          }`}>
            <div className="flex flex-col gap-0.5">
              <div className="w-0.5 h-0.5 rounded-full bg-text-tertiary" />
              <div className="w-0.5 h-0.5 rounded-full bg-text-tertiary" />
              <div className="w-0.5 h-0.5 rounded-full bg-text-tertiary" />
            </div>
          </div>
        </div>

        {/* Right Panel - Visualization */}
        <div
          className="flex flex-col bg-surface-raised overflow-hidden"
          style={{ width: `${100 - splitPercent}%` }}
        >
          <VisualizationPanel key={trial.sessionId ?? trial.configPath ?? ''} trialState={trial.state}
            connected={trial.isConnected} capabilities={trial.capabilities} camera={trial.camera}
            cameraUnavailable={trial.cameraUnavailable}/>
        </div>
      </main>
    </div>
  );
}

export default App;
