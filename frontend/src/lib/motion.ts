import { useGSAP } from "@gsap/react";
import gsap from "gsap";

gsap.registerPlugin(useGSAP);

/** True when the user asked the system for less motion: animations then jump to their end state. */
export const reducedMotion = () =>
  typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Duration helper: 0 under reduced motion. */
export const d = (seconds: number) => (reducedMotion() ? 0 : seconds);

export { gsap, useGSAP };
