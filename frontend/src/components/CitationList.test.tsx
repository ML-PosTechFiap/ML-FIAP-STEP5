import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { CitationList } from "./CitationList";

describe("CitationList", () => {
  it("renders citation buttons with doc_id, chunk_id, and score", () => {
    const html = renderToStaticMarkup(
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

    expect(html).toContain("manual-1");
    expect(html).toContain("c-02");
    expect(html).toContain("0.91");
  });

  it("renders nothing when citations list is empty", () => {
    expect(renderToStaticMarkup(<CitationList citations={[]} />)).toBe("");
  });
});
