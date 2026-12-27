import { useEffect, useRef, useState, type ReactNode } from "react";

import { MobileHeader, Sidebar, Topbar, type ApiState, type Tab } from "./components/Sidebar";
import { api, type Health } from "./lib/api";
import { d, gsap, useGSAP } from "./lib/motion";
import { CopilotView } from "./views/CopilotView";
import { DriftView } from "./views/DriftView";
import { QualityView } from "./views/QualityView";
import { ReviewView } from "./views/ReviewView";
import { ProjectView } from "./views/ProjectView";
import { TriageView } from "./views/TriageView";

function Page({ children }: { children: ReactNode }) {
  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-6xl px-4 py-6 md:px-8 md:py-8">{children}</div>
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState<Tab>("copilot");
  const [chatKey, setChatKey] = useState(0);
  const [apiState, setApiState] = useState<ApiState>({ health: null, down: false });
  const view = useRef<HTMLDivElement>(null);

  useEffect(() => {
    api
      .health()
      .then((result) => setApiState(result.code === 200 ? { health: result.body as Health, down: false } : { health: null, down: true }))
      .catch(() => setApiState({ health: null, down: true }));
  }, []);

  useGSAP(
    () => {
      gsap.fromTo(view.current, { opacity: 0 }, { opacity: 1, duration: d(0.2), ease: "none" });
    },
    { dependencies: [tab] },
  );

  const newChat = () => {
    setTab("copilot");
    setChatKey((key) => key + 1);
  };

  return (
    <div className="flex h-full">
      <Sidebar tab={tab} onTab={setTab} onNewChat={newChat} api={apiState} />
      <div className="flex min-w-0 flex-1 flex-col">
        <MobileHeader tab={tab} onTab={setTab} onNewChat={newChat} />
        <Topbar tab={tab} onTab={setTab} onNewChat={newChat} api={apiState} />
        <main ref={view} className="min-h-0 flex-1">
          {/* The chat stays mounted, so switching sections keeps the conversation. */}
          <div hidden={tab !== "copilot"} className="h-full">
            <CopilotView key={chatKey} />
          </div>
          {tab === "triage" && (
            <Page>
              <TriageView />
            </Page>
          )}
          {tab === "drift" && (
            <Page>
              <DriftView />
            </Page>
          )}
          {tab === "quality" && (
            <Page>
              <QualityView />
            </Page>
          )}
          {tab === "review" && (
            <Page>
              <ReviewView />
            </Page>
          )}
          {tab === "project" && (
            <Page>
              <ProjectView />
            </Page>
          )}
        </main>
      </div>
    </div>
  );
}
