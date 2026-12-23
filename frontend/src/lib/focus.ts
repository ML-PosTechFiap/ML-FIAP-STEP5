// Small pure helpers behind the keyboard behaviour (tested in focus.test.ts); the DOM calls stay in the components.

/** Index that Tab (or Shift+Tab) lands on inside a trap of `count` focusable elements; -1 when there is none. */
export function nextTrapIndex(current: number, count: number, backwards: boolean): number {
  if (count <= 0) return -1;
  if (current < 0 || current >= count) return backwards ? count - 1 : 0; // focus was outside the trap
  return backwards ? (current - 1 + count) % count : (current + 1) % count;
}

/** First candidate that can take focus now (still in the page and visible), or null. */
export function pickFocusTarget<T extends { usable: boolean }>(candidates: (T | null | undefined)[]): T | null {
  return candidates.find((candidate): candidate is T => !!candidate && candidate.usable) ?? null;
}
