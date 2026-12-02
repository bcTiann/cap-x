import type { EventPage, WebEvent } from './events';

export const EVENT_PAGE_SIZE = 100;

export function readEventPage(id: string, after: number, page: EventPage) {
  const events: WebEvent[] = [];
  const seen = new Set<number>();
  for (const event of page.events) {
    if (event.version !== 1 || event.attemptId !== id || !Number.isSafeInteger(event.seq)
      || event.seq <= after || seen.has(event.seq)) continue;
    events.push(event);
    seen.add(event.seq);
  }
  events.sort((left, right) => left.seq - right.seq);
  const next = events.at(-1)?.seq ?? after;
  return {events, next, hasMore: events.length > 0 && page.events.length >= EVENT_PAGE_SIZE};
}
