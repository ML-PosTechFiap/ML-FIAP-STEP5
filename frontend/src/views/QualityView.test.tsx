// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import fixture from "../../../tests/fixtures/quality_report.sample.json";
import type { QualityReport } from "../lib/api";
import { changedInputs, filterFailures, kpiDelta } from "../lib/quality";
import { QualityView } from "./QualityView";

const report = fixture as unknown as QualityReport;

// The previous report: same questions except one file (new hash), a lower answer_hit and a higher false refusal.
const previous: QualityReport = {
  ...report,
  generated_at: "2026-01-01T10:00:00+00:00",
  inputs: report.inputs.map((input, index) => (index === 1 ? { ...input, sha256: "f".repeat(64) } : input)),
  kpis: report.kpis.map((kpi) => (kpi.id === "answer_hit" ? { ...kpi, value: kpi.value - 0.05 } : kpi.id === "false_refusal" ? { ...kpi, value: kpi.value + 0.02 } : kpi)),
};

function respond(code: number, body: unknown) {
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(body), { status: code })));
}

beforeEach(() => vi.unstubAllGlobals());
afterEach(cleanup);

describe("quality helpers", () => {
  it("compares KPIs by id and dataset, and reads a lower error as an improvement", () => {
    const hit = report.kpis.find((kpi) => kpi.id === "answer_hit")!;
    expect(kpiDelta(hit, previous)?.change).toBeCloseTo(0.05);
    expect(kpiDelta(hit, previous)?.good).toBe(true);
    const refusal = report.kpis.find((kpi) => kpi.id === "false_refusal");
    if (refusal) expect(kpiDelta(refusal, previous)?.good).toBe(true);
    expect(kpiDelta(hit, null)).toBeNull();
  });
  it("lists the inputs whose hash changed", () => {
    expect(changedInputs(report, previous)).toEqual([report.inputs[1].name]);
    expect(changedInputs(report, report)).toEqual([]);
  });
  it("filters failures by category", () => {
    const category = report.failures[0].category;
    expect(filterFailures(report.failures, category).every((item) => item.category === category)).toBe(true);
    expect(filterFailures(report.failures, null)).toHaveLength(report.failures.length);
  });
});

describe("QualityView", () => {
  it("shows a loading state, then KPIs with N, the chart, the delta, the date and the hash warning", async () => {
    respond(200, { report, previous });
    render(<QualityView />);
    expect(screen.getByRole("status").textContent).toMatch(/Carregando/);
    const kpis = await screen.findByRole("list", { name: "Indicadores" });
    expect(within(kpis).getAllByRole("listitem")).toHaveLength(report.kpis.length);
    expect(within(kpis).getAllByText(/N = \d+/).length).toBe(report.kpis.length);
    expect(within(kpis).getByText(/\+5,0 p\.p\./)).toBeTruthy();
    expect(screen.getByRole("img", { name: /Recusas por limiar/ })).toBeTruthy();
    expect(screen.getByRole("alert").textContent).toMatch(/hash de .* mudou/);
    expect(screen.getByText(/Relatório de exemplo/)).toBeTruthy();
    expect(document.querySelectorAll("time").length).toBe(2);
  });

  it("filters the failures by category with the keyboard-reachable chips", async () => {
    respond(200, { report, previous: null });
    render(<QualityView />);
    await screen.findByRole("list", { name: "Indicadores" });
    const total = report.failures.length;
    const table = () => screen.getByRole("table", { name: /Perguntas que falharam/ });
    expect(within(table()).getAllByRole("row")).toHaveLength(total + 1);
    const chip = screen.getAllByRole("button", { pressed: false }).find((button) => !/^Todas/.test(button.textContent ?? ""))!;
    const count = Number(/\((\d+)\)/.exec(chip.textContent ?? "")![1]);
    fireEvent.click(chip);
    expect(chip.getAttribute("aria-pressed")).toBe("true");
    expect(count).toBeLessThanOrEqual(total);
    expect(within(table()).getAllByRole("row")).toHaveLength(count + 1);
    expect(screen.getByText(`${count} de ${total}`)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /^Todas/ }));
    expect(within(table()).getAllByRole("row")).toHaveLength(total + 1);
    expect(screen.getByText(/Sem relatório anterior/)).toBeTruthy();
  });

  it("explains a missing report (404) without an alert", async () => {
    respond(404, { detail: "Relatório de qualidade não gerado: rode python -m src.rag.quality_report." });
    render(<QualityView />);
    expect(await screen.findByText("Ainda não há relatório")).toBeTruthy();
    expect(screen.getByRole("status").textContent).toMatch(/quality_report/);
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("shows an alert when the API fails", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new Error("down"))));
    render(<QualityView />);
    await waitFor(() => expect(screen.getByRole("alert").textContent).toMatch(/Não foi possível falar com a API/));
  });

  it("shows an empty state when there are no failures", async () => {
    respond(200, { report: { ...report, failures: [] }, previous: null });
    render(<QualityView />);
    expect(await screen.findByText("Nenhuma falha neste relatório.")).toBeTruthy();
  });
});
