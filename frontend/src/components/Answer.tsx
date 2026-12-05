import { FileText } from "lucide-react";
import { useMemo, useRef } from "react";

import { d, gsap, useGSAP } from "../lib/motion";
import { tokenize } from "../lib/pipeline";

/**
 * Answer text revealed word by word. Words and citations are React nodes built from plain text (never HTML),
 * so an LLM answer or a manual excerpt cannot inject markup into the page.
 */
export function Answer({ text, animate, onCite }: { text: string; animate: boolean; onCite?: (page: number) => void }) {
  const root = useRef<HTMLParagraphElement>(null);
  const tokens = useMemo(() => tokenize(text), [text]);

  useGSAP(
    () => {
      if (!animate) return;
      const words = gsap.utils.toArray<HTMLElement>(".tok");
      const stagger = Math.min(0.03, 1.4 / Math.max(words.length, 1));
      gsap.fromTo(
        words,
        { opacity: 0, y: 4, filter: "blur(6px)" },
        { opacity: 1, y: 0, filter: "blur(0px)", duration: d(0.45), stagger: d(stagger), ease: "power2.out", clearProps: "filter" },
      );
    },
    { scope: root, dependencies: [text, animate] },
  );

  return (
    <p ref={root} className="text-[15px] leading-7 text-ink-100">
      {tokens.map((token, index) => {
        if (token.kind === "break") return <br key={index} />;
        if (token.kind === "cite") {
          return (
            <button
              key={index}
              type="button"
              onClick={() => onCite?.(token.page)}
              className="tok mx-0.5 inline-flex translate-y-[-1px] items-center gap-1 rounded-md bg-brand-500/15 px-1.5 py-px align-middle text-xs font-semibold text-brand-400 ring-1 ring-inset ring-brand-500/30 transition hover:bg-brand-500/25"
              title={`Ver o trecho da página ${token.page}`}
            >
              <FileText className="size-3" aria-hidden />
              pág. {token.page}
            </button>
          );
        }
        return (
          <span key={index}>
            <span className="tok inline-block">{token.text}</span>{" "}
          </span>
        );
      })}
    </p>
  );
}
