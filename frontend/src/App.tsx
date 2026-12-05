import { useRef, useState } from "react";

import { Aurora } from "./components/Aurora";
import { TopBar, type Tab } from "./components/TopBar";
import { d, gsap, useGSAP } from "./lib/motion";
import { CopilotView } from "./views/CopilotView";
import { DriftView } from "./views/DriftView";
import { ProjectView } from "./views/ProjectView";
import { TriageView } from "./views/TriageView";

export default function App() {
  const [tab, setTab] = useState<Tab>("copilot");
  const view = useRef<HTMLDivElement>(null);

  useGSAP(
    () => {
      gsap.fromTo(view.current, { opacity: 0, y: 10 }, { opacity: 1, y: 0, duration: d(0.45), ease: "power2.out" });
    },
    { dependencies: [tab] },
  );

  return (
    <div className="min-h-full">
      <Aurora />
      <TopBar tab={tab} onTab={setTab} />
      <main className="mx-auto max-w-[1400px] px-5 py-5">
        <div ref={view}>
          {/* The chat stays mounted, so switching tabs keeps the conversation. */}
          <div hidden={tab !== "copilot"}>
            <CopilotView />
          </div>
          {tab === "triage" && <TriageView />}
          {tab === "drift" && <DriftView />}
          {tab === "project" && <ProjectView />}
        </div>
      </main>
      <footer className="mx-auto max-w-[1400px] px-5 pb-6 text-[11px] text-ink-400">
        Respostas vindas só do manual em PDF do roteador fictício Orbitlink AX3000. Esta página chama a própria API; nada é guardado
        no navegador.
      </footer>
    </div>
  );
}
