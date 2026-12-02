import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  ChatMessage,
  SessionState,
  WSEvent,
  StartTrialRequest,
  LoadConfigResponse,
  SessionSnapshot,
  StartTrialResponse,
  TrialSettings,
  VisualizationCapabilities,
} from '../types/messages';
import { useWebSocket } from './useWebSocket';

interface TrialState {
  sessionId: string | null;
  state: SessionState;
  messages: ChatMessage[];
  configPath: string | null;
  taskPrompt: string | null;
  settings: TrialSettings;
  capabilities?: VisualizationCapabilities;
  camera: {image: string; timestamp: string; source?: string} | null;
  cameraUnavailable: boolean;
  error: string | null;
}

const initialState: TrialState = {
  sessionId: null,
  state: 'idle',
  messages: [],
  configPath: null,
  taskPrompt: null,
  settings: {},
  camera: null,
  cameraUnavailable: false,
  error: null,
};

async function readResponse<T>(response: Response): Promise<T> {
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === 'string' ? data.detail : 'The request could not be completed.');
  }
  return data;
}

function post(path: string, payload: unknown, signal?: AbortSignal) {
  return fetch(path, {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload), signal,
  });
}

let messageIdCounter = 0;
function generateMessageId(): string {
  return `msg-${Date.now()}-${++messageIdCounter}`;
}

export function useTrialState() {
  const [trialState, setTrialState] = useState<TrialState>(initialState);
  const selectedSession = useRef<string | null>(null);
  const previousSession = useRef<string | null>(null);
  const stopTimer = useRef<number>();
  const loadingConfig = useRef(0);
  const starting = useRef(false);

  const addMessage = useCallback((message: Omit<ChatMessage, 'id'>) => {
    const fullMessage: ChatMessage = {
      ...message,
      id: generateMessageId(),
    };
    setTrialState((prev) => ({
      ...prev,
      messages: [...prev.messages, fullMessage],
    }));
    return fullMessage.id;
  }, []);

  const handleWSMessage = useCallback(
    (event: WSEvent) => {
      switch (event.type) {
        case 'state_update':
          if (event.state !== 'running' && event.state !== 'awaiting_user_input'
              && event.state !== 'loading_config') {
            clearTimeout(stopTimer.current);
            stopTimer.current = undefined;
          }
          setTrialState(prev => ({
            ...prev, state: event.state, settings: {...prev.settings, ...event.settings},
            capabilities: event.capabilities ?? prev.capabilities,
          }));
          break;

        case 'settings_update':
          setTrialState(prev => ({...prev, settings: {...prev.settings, ...event.settings}}));
          break;

        case 'environment_init':
          // Update or add environment init message
          setTrialState((prev) => {
            const messages = [...prev.messages];
            const capabilities = event.capabilities ?? (event.visualization_mode
              ? {viser: event.visualization_mode === 'viser', camera: true} : prev.capabilities);

            // Check if this is a completion status
            const isComplete = event.status === 'complete' || event.status === 'description_complete';

            // Update taskPrompt if a substituted prompt was sent with the complete event
            const updatedTaskPrompt = (event.status === 'complete' && event.description_content)
              ? event.description_content
              : prev.taskPrompt;

            if (isComplete) {
              // Mark ALL executing env_init messages as complete
              let foundAny = false;
              for (let i = 0; i < messages.length; i++) {
                if (messages[i].type === 'environment_init' && messages[i].isExecuting) {
                  messages[i] = {
                    ...messages[i],
                    content: event.message || messages[i].content,
                    initStatus: event.status,
                    isExecuting: false,
                    descriptionContent: event.description_content || messages[i].descriptionContent,
                  };
                  foundAny = true;
                }
              }
              if (foundAny) {
                return { ...prev, messages, taskPrompt: updatedTaskPrompt, capabilities };
              }
            } else {
              // For in-progress statuses, update the last executing message or add new
              const existingIdx = messages.findLastIndex(
                (m: ChatMessage) => m.type === 'environment_init' && m.isExecuting
              );
              if (existingIdx >= 0) {
                // Update existing message with new status
                messages[existingIdx] = {
                  ...messages[existingIdx],
                  content: event.message || messages[existingIdx].content,
                  initStatus: event.status,
                };
                return { ...prev, messages, capabilities, taskPrompt: updatedTaskPrompt };
              }
            }

            // Add new message if no existing one to update
            messages.push({
              id: `msg-${Date.now()}-${++messageIdCounter}`,
              type: 'environment_init',
              timestamp: event.timestamp,
              content: event.message || 'Initializing...',
              initStatus: event.status,
              isExecuting: !isComplete,
              descriptionContent: event.description_content || undefined,
            });
            return { ...prev, messages, capabilities, taskPrompt: updatedTaskPrompt };
          });
          break;

        case 'model_thinking':
          addMessage({
            type: 'model_thinking',
            timestamp: event.timestamp,
            thinkingPhase: event.phase,
            isExecuting: true,
          });
          break;

        case 'model_streaming_start':
          // Create a new streaming/generating message
          addMessage({
            type: 'model_streaming',
            timestamp: event.timestamp,
            thinkingPhase: event.phase,
            isStreaming: true,
            content: '',
            reasoning: '',
            startTime: Date.now(),
            turnNumber: event.turn_number,
            modelUsed: event.model_name,
          });
          break;

        case 'model_streaming_delta':
          // Update the streaming message with new content
          setTrialState((prev) => {
            const messages = [...prev.messages];
            const streamingIdx = messages.findLastIndex(
              (m: ChatMessage) => m.type === 'model_streaming' && m.isStreaming
            );
            if (streamingIdx >= 0) {
              const msg = messages[streamingIdx];
              messages[streamingIdx] = {
                ...msg,
                content: (msg.content || '') + (event.content_delta || ''),
                reasoning: (msg.reasoning || '') + (event.reasoning_delta || ''),
              };
            }
            return { ...prev, messages };
          });
          break;

        case 'model_streaming_end':
          // Finalize the streaming message
          setTrialState((prev) => {
            const messages = [...prev.messages];
            const streamingIdx = messages.findLastIndex(
              (m: ChatMessage) => m.type === 'model_streaming' && m.isStreaming
            );
            if (streamingIdx >= 0) {
              messages[streamingIdx] = {
                ...messages[streamingIdx],
                type: 'model_response',
                isStreaming: false,
                content: event.content,
                reasoning: event.reasoning,
                codeBlocks: event.code_blocks,
                decision: event.decision,
                endTime: Date.now(),
              };
            } else {
              messages.push({
                id: generateMessageId(), type: 'model_response', timestamp: event.timestamp,
                content: event.content, reasoning: event.reasoning,
                codeBlocks: event.code_blocks, decision: event.decision,
              });
            }
            return { ...prev, messages };
          });
          break;

        case 'model_response':
          // Remove the last thinking message (for non-streaming responses)
          setTrialState((prev) => ({
            ...prev,
            messages: prev.messages.filter(
              (m) => !(m.type === 'model_thinking' && m.isExecuting)
            ),
          }));
          addMessage({
            type: 'model_response',
            timestamp: event.timestamp,
            content: event.content,
            reasoning: event.reasoning,
            codeBlocks: event.code_blocks,
            decision: event.decision,
          });
          break;

        case 'code_execution_start':
          addMessage({
            type: 'code_execution',
            timestamp: event.timestamp,
            blockIndex: event.block_index,
            codeBlocks: [event.code],
            isExecuting: true,
            executionSteps: [],  // Initialize empty execution steps array
          });
          break;

        case 'execution_step':
          // Append execution step to the current code_execution message
          setTrialState((prev) => {
            const messages = [...prev.messages];
            const execIdx = messages.findLastIndex(
              (m: ChatMessage) => m.type === 'code_execution' && m.blockIndex === event.block_index
            );
            if (execIdx >= 0) {
              const msg = messages[execIdx];
              const existingSteps = msg.executionSteps || [];
              const existingStepIdx = existingSteps.findIndex((step) =>
                event.step_id && step.stepId
                  ? step.stepId === event.step_id
                  : step.stepIndex === event.step_index
              );
              const step = {
                toolName: event.tool_name,
                text: event.text,
                images: event.images,
                stepIndex: event.step_index,
                stepId: event.step_id,
                status: event.status,
                details: event.details,
                highlight: event.highlight,
              };
              const newSteps = [...existingSteps];
              if (existingStepIdx >= 0) newSteps[existingStepIdx] = step;
              else newSteps.push(step);
              messages[execIdx] = {
                ...msg,
                executionSteps: newSteps,
              };
            }
            return { ...prev, messages };
          });
          break;

        case 'code_execution_result':
          // Update the last code execution message
          setTrialState((prev) => {
            const messages = [...prev.messages];
            const lastExecIdx = messages.findLastIndex(
              (m: ChatMessage) => m.type === 'code_execution' && m.blockIndex === event.block_index
            );
            if (lastExecIdx >= 0) {
              messages[lastExecIdx] = {
                ...messages[lastExecIdx],
                isExecuting: false,
                success: event.success,
                stdout: event.stdout,
                stderr: event.stderr,
                reward: event.reward,
                taskCompleted: event.task_completed,
              };
            }
            return { ...prev, messages };
          });
          break;

        case 'camera_frame':
          if (event.status === 'unavailable') {
            setTrialState(prev => ({...prev, cameraUnavailable: true}));
          } else if (typeof event.image_base64 === 'string' && event.image_base64) {
            const camera = {image: event.image_base64, timestamp: event.timestamp, source: event.source};
            setTrialState(prev => ({...prev, camera, cameraUnavailable: false}));
          }
          break;

        case 'visual_feedback':
          addMessage({
            type: 'visual_feedback',
            timestamp: event.timestamp,
            imageBase64: event.image_base64,
            content: event.description,
          });
          break;

        case 'image_analysis':
          addMessage({
            type: 'image_analysis',
            timestamp: event.timestamp,
            content: event.content,
            analysisType: event.analysis_type,
            modelUsed: event.model_used,
          });
          break;

        case 'user_prompt_request':
          addMessage({
            type: 'system',
            timestamp: event.timestamp,
            content: `Executed ${event.executed_code_blocks} block${event.executed_code_blocks !== 1 ? 's' : ''}. Type feedback or click Continue.`,
          });
          break;

        case 'trial_complete':
          addMessage({
            type: 'completion',
            timestamp: event.timestamp,
            success: event.success,
            reward: event.total_reward,
            taskCompleted: event.task_completed,
            modelFinished: event.model_finished,
            summary: event.summary,
          });
          break;

        case 'error':
          addMessage({
            type: 'error',
            timestamp: event.timestamp,
            error: event.message,
          });
          setTrialState((prev) => ({ ...prev, error: event.message }));
          break;
      }
    },
    [addMessage]
  );

  const {connection, isConnected, connect, disconnect, send} = useWebSocket({
    onMessage: handleWSMessage,
    onUnavailable: id => {
      if (selectedSession.current === id) {
        setTrialState(prev => ({...prev, error: 'This session is no longer available. Reload to recover the current trial.'}));
      }
    },
  });

  const attachSession = useCallback((snapshot: SessionSnapshot, configPath?: string) => {
    const id = snapshot.session_id;
    const changed = selectedSession.current !== id;
    selectedSession.current = id;
    previousSession.current = id;
    if (changed) clearTimeout(stopTimer.current);
    setTrialState(prev => ({
      ...prev, sessionId: id, configPath: snapshot.config_path ?? configPath ?? prev.configPath,
      state: snapshot.state ?? (changed ? 'loading_config' : prev.state),
      messages: changed ? [] : prev.messages, camera: changed ? null : prev.camera,
      cameraUnavailable: changed ? false : prev.cameraUnavailable,
      settings: snapshot.settings ?? prev.settings,
      capabilities: snapshot.capabilities ?? (changed ? undefined : prev.capabilities),
      error: null,
    }));
    connect(id);
  }, [connect]);

  const checkActiveSession = useCallback(async (signal?: AbortSignal) => {
    const response = await fetch('/api/active-session', {signal});
    const snapshot = await readResponse<SessionSnapshot | {session_id: null}>(response);
    return snapshot.session_id ? snapshot : null;
  }, []);

  const loadConfig = useCallback(async (configPath: string, signal?: AbortSignal) => {
    const id = ++loadingConfig.current;
    try {
      const response = await post('/api/load-config', {config_path: configPath}, signal);
      const config = await readResponse<LoadConfigResponse>(response);
      if (signal?.aborted || id !== loadingConfig.current) return null;
      selectedSession.current = null;
      disconnect();
      setTrialState({
        ...initialState, configPath, taskPrompt: config.task_prompt,
        settings: config.settings ?? {}, capabilities: config.capabilities,
      });
      return config;
    } catch (error) {
      if (!signal?.aborted && id === loadingConfig.current) {
        setTrialState(prev => ({...prev, error: error instanceof Error ? error.message : 'Could not load the configuration.'}));
      }
      return null;
    }
  }, [disconnect]);

  const startTrial = useCallback(async (request: StartTrialRequest, signal?: AbortSignal) => {
    if (starting.current || signal?.aborted) return false;
    starting.current = true;
    ++loadingConfig.current;
    setTrialState(prev => ({...prev, sessionId: null, state: 'loading_config', error: null}));
    try {
      const expected = request.auto_start ? undefined : previousSession.current ?? undefined;
      const response = await post('/api/start-trial', {...request, expected_session_id: expected}, signal);
      const snapshot = await readResponse<StartTrialResponse>(response);
      if (signal?.aborted) return false;
      attachSession(snapshot, request.config_path);
      return true;
    } catch (error) {
      if (!signal?.aborted) {
        setTrialState(prev => ({
          ...prev, sessionId: selectedSession.current, state: 'error',
          error: error instanceof Error ? error.message : 'Could not start the trial.',
        }));
      }
      return false;
    } finally {
      starting.current = false;
    }
  }, [attachSession]);

  const stopTrial = useCallback(() => {
    const id = selectedSession.current;
    if (!id) return;
    clearTimeout(stopTimer.current);
    const applyStopState = (state: SessionState) => {
      if (selectedSession.current === id) setTrialState(prev => ({...prev, state, error: null}));
    };
    const confirmStatus = async () => {
      if (selectedSession.current !== id) return false;
      try {
        const snapshot = await readResponse<SessionSnapshot>(
          await fetch('/api/session/' + encodeURIComponent(id)),
        );
        const state = snapshot.state;
        if (!state || ['running', 'awaiting_user_input', 'loading_config'].includes(state)) return false;
        applyStopState(state);
        if (state === 'stopping') stopTimer.current = window.setTimeout(confirmStatus, 750);
        return true;
      } catch {
        return false;
      }
    };
    const throughRest = async () => {
      if (selectedSession.current !== id) return;
      try {
        const result = await readResponse<{status: 'stopped' | 'stopping'}>(
          await post('/api/stop', {session_id: id}),
        );
        applyStopState(result.status);
        if (result.status === 'stopping') stopTimer.current = window.setTimeout(confirmStatus, 750);
      } catch {
        if (!await confirmStatus() && selectedSession.current === id) {
          setTrialState(prev => ({...prev, error: 'Stop could not be confirmed. Try again.'}));
        }
      }
    };
    if (send({type: 'stop'})) {
      stopTimer.current = window.setTimeout(throughRest, 1000);
    } else {
      void throughRest();
    }
  }, [send]);

  const injectPrompt = useCallback((text: string) => {
    if (!send({type: 'inject_prompt', text})) return false;
    addMessage({type: 'user_prompt', timestamp: new Date().toISOString(), content: text});
    return true;
  }, [send, addMessage]);

  const resumeTrial = useCallback(() => send({type: 'resume'}), [send]);

  const updateSettings = useCallback((awaitUserInput: boolean) => {
    if (!send({type: 'update_settings', await_user_input_each_turn: awaitUserInput})) return false;
    setTrialState(prev => ({
      ...prev, settings: {...prev.settings, await_user_input_each_turn: awaitUserInput},
    }));
    return true;
  }, [send]);

  const reset = useCallback(() => {
    clearTimeout(stopTimer.current);
    selectedSession.current = null;
    disconnect();
    setTrialState(prev => ({
      ...initialState, configPath: prev.configPath, taskPrompt: prev.taskPrompt,
      settings: prev.settings, capabilities: prev.capabilities,
    }));
  }, [disconnect]);

  useEffect(() => () => clearTimeout(stopTimer.current), []);

  return {
    ...trialState, connection, isConnected, loadConfig, startTrial, stopTrial,
    injectPrompt, resumeTrial, updateSettings, reset, checkActiveSession, attachSession,
  };
}
