import { useRef } from "react";

import { gsap, reducedMotion, useGSAP } from "../lib/motion";

/** Slow-moving gradient glows behind the app (decorative only). */
export function Aurora() {
  const root = useRef<HTMLDivElement>(null);
  useGSAP(
    () => {
      if (reducedMotion()) return;
      gsap.utils.toArray<HTMLElement>(".blob").forEach((blob, index) => {
        gsap.to(blob, {
          x: gsap.utils.random(-140, 140),
          y: gsap.utils.random(-90, 90),
          scale: gsap.utils.random(0.85, 1.25),
          duration: gsap.utils.random(14, 22),
          ease: "sine.inOut",
          repeat: -1,
          yoyo: true,
          delay: index * 0.8,
        });
      });
    },
    { scope: root },
  );
  return (
    <div ref={root} aria-hidden className="pointer-events-none fixed inset-0 -z-10 overflow-hidden">
      <div className="grid-bg absolute inset-0" />
      <div className="blob absolute -top-40 left-[8%] size-[520px] rounded-full bg-brand-500/20 blur-[120px]" />
      <div className="blob absolute top-[30%] right-[-6%] size-[460px] rounded-full bg-brand-600/15 blur-[120px]" />
      <div className="blob absolute bottom-[-20%] left-[35%] size-[520px] rounded-full bg-brand-400/10 blur-[130px]" />
    </div>
  );
}
