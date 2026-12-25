import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { CitationList } from "./CitationList";

describe("CitationList", () => {
  it("displays clickable citations and reveals the exact snippet on click", () => {
    render(
      <CitationList
        citations={[
          {
            doc_id: "manual-1",
            chunk_id: "c-02",
            score: 0.91,
            snippet: "If the power light is blinking amber, wait 2 minutes.",
          },
        ]}
      />,
    );

    const btn = screen.getByRole("button", { name: /manual-1 · c-02 \(0\.91\)/i });
    expect(screen.queryByTestId("citation-snippet")).toBeNull();

    fireEvent.click(btn);
    expect(screen.getByTestId("citation-snippet").textContent).toBe(
      "If the power light is blinking amber, wait 2 minutes.",
    );
  });
});
