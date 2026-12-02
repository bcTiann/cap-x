import { useEffect, useRef, useState } from 'react';
import { getJson } from './attempts';
import { readEventPage } from './eventCursor';
import { eventsURL } from './events';
import type { EventPage, WebEvent } from './events';

export function useAttemptEvents(attemptId: string, live: boolean, terminal: boolean) {
  const [events, setEvents] = useState<WebEvent[]>([]);
  const [error, setError] = useState('');
  const [eventsLoaded, setEventsLoaded] = useState(false);
  const cursor = useRef({attemptId, after: -1});
  useEffect(() => {
    const controller = new AbortController();
    let timer: number;
    if (cursor.current.attemptId !== attemptId) {
      cursor.current = {attemptId, after: -1};
      setEvents([]);
      setEventsLoaded(false);
      setError('');
    }
    async function poll() {
      const after = cursor.current.after;
      let again = true;
      let delay = 400;
      try {
        const page = await getJson<EventPage>(eventsURL(attemptId) + '?after=' + after, controller.signal);
        if (controller.signal.aborted || cursor.current.attemptId !== attemptId) return;
        const {events: feed, next, hasMore} = readEventPage(attemptId, after, page);
        cursor.current.after = next;
        if (feed.length) {
          setEvents(previous => {
            const last = previous.at(-1)?.seq ?? -1;
            return [...previous, ...feed.filter(event => event.seq > last)];
          });
        }
        setError('');
        if (!hasMore) setEventsLoaded(true);
        again = hasMore || live;
        if (hasMore) delay = 0;
      } catch {
        if (!controller.signal.aborted) setError('事件连接暂时中断，正在重试。');
        delay = 1500;
      } finally {
        if (!controller.signal.aborted && again) timer = window.setTimeout(poll, delay);
      }
    }
    poll();
    return () => {controller.abort(); clearTimeout(timer);};
  }, [attemptId, live, terminal]);
  return {events, error, eventsLoaded};
}
