import { useCallback, useEffect, useRef, useState } from 'react';
import type { WSCommand, WSEvent } from '../types/messages';

type Connection = 'idle' | 'connecting' | 'connected' | 'reconnecting' | 'closed';

interface UseWebSocketOptions {
  onMessage: (event: WSEvent) => void;
  onUnavailable?: (sessionId: string) => void;
}

interface Subscription {
  id: string;
  sequence: number;
  retry: number;
  timer?: number;
  socket?: WebSocket;
}

export function useWebSocket(options: UseWebSocketOptions) {
  const [connection, setConnection] = useState<Connection>('idle');
  const subscription = useRef<Subscription | null>(null);
  const callbacks = useRef(options);
  useEffect(() => {callbacks.current = options;}, [options]);

  const close = useCallback(() => {
    const previous = subscription.current;
    subscription.current = null;
    clearTimeout(previous?.timer);
    previous?.socket?.close();
  }, []);

  const open = useCallback(function open(owner: Subscription) {
    if (subscription.current !== owner) return;
    const url = new URL('/ws/' + encodeURIComponent(owner.id), window.location.href);
    url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
    if (owner.sequence >= 0) url.searchParams.set('after', String(owner.sequence));
    const socket = new WebSocket(url);
    owner.socket = socket;
    const current = () => subscription.current === owner && owner.socket === socket;

    socket.onopen = () => {
      if (!current()) return;
      owner.retry = 0;
      setConnection('connected');
    };
    socket.onmessage = message => {
      if (!current()) return;
      let event: WSEvent;
      try {
        event = JSON.parse(message.data);
      } catch {
        return;
      }
      if (event.session_id !== owner.id) return;
      if (typeof event.seq === 'number' && Number.isInteger(event.seq)) {
        if (event.seq <= owner.sequence) return;
        owner.sequence = event.seq;
      }
      callbacks.current.onMessage(event);
    };
    socket.onclose = event => {
      if (!current()) return;
      if (event.code === 4001 || event.code === 4004) {
        subscription.current = null;
        setConnection('closed');
        callbacks.current.onUnavailable?.(owner.id);
        return;
      }
      setConnection('reconnecting');
      owner.timer = window.setTimeout(() => open(owner), Math.min(3000, 250 * 2 ** owner.retry++));
    };
  }, []);

  const connect = useCallback((id: string) => {
    if (subscription.current?.id === id) return;
    close();
    setConnection('connecting');
    const owner = {id, sequence: -1, retry: 0};
    subscription.current = owner;
    open(owner);
  }, [close, open]);

  const disconnect = useCallback(() => {
    close();
    setConnection('idle');
  }, [close]);

  const send = useCallback((command: WSCommand) => {
    const socket = subscription.current?.socket;
    if (!socket || socket.readyState !== WebSocket.OPEN) return false;
    try {
      socket.send(JSON.stringify(command));
      return true;
    } catch {
      return false;
    }
  }, []);

  useEffect(() => close, [close]);
  return {connection, isConnected: connection === 'connected', connect, disconnect, send};
}
