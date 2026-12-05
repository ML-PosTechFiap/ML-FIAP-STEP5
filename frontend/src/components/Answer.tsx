import { useMemo, useRef } from "react";

import { d, gsap, useGSAP } from "../lib/motion";
import { tokenize } from "../lib/pipeline";

/**
 * Answer text, revealed quickly word by word like a streamed reply. Words and citations are React nodes built
 * from plain text (never HTML), so an LLM answer or a manual excerpt cannot inject markup into the page.
 */
export function Answer({ text, animate, onCite }: { text: string; animate: boolean; onCite?: (page: number) => void }) {
  const root = useRef<HTMLParagraphElement>(null);
  const tokens = useMemo(() => tokenize(text), [text]);

  useGSAP(
    () => {
      if (!animate) return;
      const words = gsap.utils.toArray<HTMLElement>(".tok");
      const stagger = Math.min(0.018, 1 / Math.max(words.length, 1));
      gsap.fromTo(words, { opacity: 0 }, { opacity: 1, duration: d(0.2), stagger: d(stagger), ease: "none" });
    },
    { scope: root, dependencies: [text, animate] },
  );

  return (
    <p ref={root} className="text-[15px] leading-7 text-ink">
      {tokens.map((token, index) => {
        if (token.kind === "break") return <br key={index} />;
        if (token.kind === "cite") {
          return (
            <button
              key={index}
              type="button"
              onClick={() => onCite?.(token.page)}
              className="tok mx-0.5 inline-flex items-center rounded bg-accent-soft px-1.5 align-[1px] text-xs leading-5 font-medium text-accent transition hover:bg-accent hover:text-on-accent"
              title={`Ver o trecho da página ${token.page}`}
            >
              p. {token.page}
            </button>
          );
        }
        return (
          <span key={index}>
            <span className="tok">{token.text}</span>{" "}
          </span>
        );
      })}
    </p>
  );
}
