import { describe, expect, it } from "vitest";

import { nextTrapIndex, pickFocusTarget } from "./focus";

describe("nextTrapIndex (focus trap of the drawer)", () => {
  it("wraps forwards and backwards", () => {
    expect(nextTrapIndex(0, 3, false)).toBe(1);
    expect(nextTrapIndex(2, 3, false)).toBe(0);
    expect(nextTrapIndex(0, 3, true)).toBe(2);
    expect(nextTrapIndex(2, 3, true)).toBe(1);
  });

  it("pulls focus in when it is outside the drawer", () => {
    expect(nextTrapIndex(-1, 3, false)).toBe(0);
    expect(nextTrapIndex(-1, 3, true)).toBe(2);
  });

  it("stays on the only element and does nothing without elements", () => {
    expect(nextTrapIndex(0, 1, false)).toBe(0);
    expect(nextTrapIndex(0, 1, true)).toBe(0);
    expect(nextTrapIndex(0, 0, false)).toBe(-1);
  });
});

describe("pickFocusTarget (where focus goes after ⌘K, Enter and Esc)", () => {
  it("prefers the element that had focus, then the chat input", () => {
    const saved = { name: "saved", usable: true };
    const input = { name: "input", usable: true };
    expect(pickFocusTarget([saved, input])?.name).toBe("saved");
    expect(pickFocusTarget([{ ...saved, usable: false }, input])?.name).toBe("input");
    expect(pickFocusTarget([null, input])?.name).toBe("input");
  });

  it("returns null when nothing can take focus", () => {
    expect(pickFocusTarget([null, { usable: false }])).toBeNull();
    expect(pickFocusTarget([])).toBeNull();
  });
});
