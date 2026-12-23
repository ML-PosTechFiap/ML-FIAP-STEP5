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

// The classifier block has its own endpoint (ClassifierBlock.test.tsx covers it): here it answers "not generated".
function respond(code: number, body: unknown) {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) =>
      String(url).includes("/demo/classifier")
        ? new Response(JSON.stringify({ detail: "Relatório do classificador não gerado." }), { status: 404 })
        : new Response(JSON.stringify(body), { status: code }),
    ),
  );
}

// Roles of the quality part only: the "Classificador" block is a <section> of its own with its own status/alert.
const own = (role: "status" | "alert") => {
  const found = screen.getAllByRole(role).filter((element) => !element.closest("[aria-labelledby=classifier-title]"));
  expect(found).toHaveLength(1);
  return found[0];
};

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
    expect(own("status").textContent).toMatch(/Carregando/);
    const kpis = await screen.findByRole("list", { name: "Indicadores" });
    expect(within(kpis).getAllByRole("listitem")).toHaveLength(report.kpis.length);
    expect(within(kpis).getAllByText(/N = \d+/).length).toBe(report.kpis.length);
    expect(within(kpis).getByText(/\+5,0 p\.p\./)).toBeTruthy();
    expect(screen.getByRole("img", { name: /Recusas por limiar/ })).toBeTruthy();
    expect(own("alert").textContent).toMatch(/hash de .* mudou/);
    expect(screen.getByText(/Relatório de exemplo/)).toBeTruthy();
    expect(document.querySelectorAll("time").length).toBe(2);
  });

  it("shows 'ignorado' for a skipped input instead of N = 0 and an empty hash, and does not flag it as changed", async () => {
    const skipped: QualityReport = {
      ...report,
      inputs: report.inputs.map((input, index) => (index === 1 ? { ...input, n: 0, file: "", sha256: "", skipped: true } : input)),
    };
    expect(changedInputs(skipped, report)).toEqual([]);
    respond(200, { report: skipped, previous: report });
    render(<QualityView />);
    const row = (await screen.findByRole("rowheader", { name: skipped.inputs[1].name })).closest("tr")!;
    expect(within(row).getByText("ignorado")).toBeTruthy();
    expect(within(row).queryByText("0")).toBeNull();
    expect(within(row).queryByText("mudou")).toBeNull();
  });

  it("filters the failures by category with the keyboard-reachable chips", async () => {
    respond(200, { report, previous: null });
    render(<QualityView />);
    await screen.findByRole("list", { name: "Indicadores" });
    const total = report.failures.length;
    const table = () => screen.getByRole("table", { name: /Perguntas que falharam/ });
    expect(within(table()).getAllByRole("row")).toHaveLength(Math.min(total, 25) + 1);
    const chip = screen.getAllByRole("button", { pressed: false }).find((button) => !/^Todas/.test(button.textContent ?? ""))!;
    const count = Number(/\((\d+)\)/.exec(chip.textContent ?? "")![1]);
    fireEvent.click(chip);
    expect(chip.getAttribute("aria-pressed")).toBe("true");
    expect(count).toBeLessThanOrEqual(total);
    expect(within(table()).getAllByRole("row")).toHaveLength(count + 1);
    expect(screen.getByText(`${count} de ${total}`)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /^Todas/ }));
    expect(within(table()).getAllByRole("row")).toHaveLength(Math.min(total, 25) + 1);
    expect(screen.getByText(/Sem relatório anterior/)).toBeTruthy();
  });

  it("explains a missing report (404) without an alert", async () => {
    respond(404, { detail: "Relatório de qualidade não gerado: rode python -m src.rag.quality_report." });
    render(<QualityView />);
    expect(await screen.findByText("Ainda não há relatório")).toBeTruthy();
    expect(own("status").textContent).toMatch(/quality_report/);
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("shows an alert when the API fails", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new Error("down"))));
    render(<QualityView />);
    await waitFor(() => expect(own("alert").textContent).toMatch(/Não foi possível falar com a API/));
  });

  it("shows an empty state when there are no failures", async () => {
    respond(200, { report: { ...report, failures: [] }, previous: null });
    render(<QualityView />);
    expect(await screen.findByText("Nenhuma falha neste relatório.")).toBeTruthy();
  });

  const manyFailures = (count: number) =>
    Array.from({ length: count }, (_, index) => ({ ...report.failures[0], id: `x:${index}`, category: index % 2 ? "non_technical" : "other_product" }));

  it("shows the failures in pages of 25 and 'Mostrar mais' adds the rest", async () => {
    respond(200, { report: { ...report, failures: manyFailures(60) }, previous: null });
    render(<QualityView />);
    await screen.findByRole("list", { name: "Indicadores" });
    const rows = () => within(screen.getByRole("table", { name: /Perguntas que falharam/ })).getAllByRole("row").length - 1;
    expect(rows()).toBe(25);
    expect(screen.getByText("Mostrando 25 de 60")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /Mostrar mais 25/ }));
    expect(rows()).toBe(50);
    fireEvent.click(screen.getByRole("button", { name: /Mostrar mais 10/ }));
    expect(rows()).toBe(60);
    expect(screen.queryByRole("button", { name: /Mostrar mais/ })).toBeNull();
    // Changing the filter starts again from the first page (30 match, 25 shown).
    fireEvent.click(screen.getByRole("button", { name: /Outro produto/ }));
    expect(rows()).toBe(25);
    expect(screen.getByText("Mostrando 25 de 30")).toBeTruthy();
  });

  it("translates the non_technical and other_product categories", async () => {
    respond(200, { report: { ...report, failures: manyFailures(4) }, previous: null });
    render(<QualityView />);
    await screen.findByRole("list", { name: "Indicadores" });
    expect(screen.getByRole("button", { name: /Não técnica \(2\)/ })).toBeTruthy();
    expect(screen.getByRole("button", { name: /Outro produto \(2\)/ })).toBeTruthy();
    expect(screen.queryByText(/non_technical|other_product/)).toBeNull();
  });

  it("makes both scrollable tables keyboard reachable regions", async () => {
    respond(200, { report, previous: null });
    render(<QualityView />);
    await screen.findByRole("list", { name: "Indicadores" });
    const regions = screen.getAllByRole("region").filter((element) => !element.closest("[aria-labelledby=classifier-title]"));
    expect(regions).toHaveLength(2);
    for (const region of regions) {
      expect(region.getAttribute("tabindex")).toBe("0");
      expect(region.getAttribute("aria-label")).toBeTruthy();
    }
  });

  it("does not go blank when optional sections are missing", async () => {
    const partial = { schema_version: "1.0", generated_at: report.generated_at, kpis: report.kpis };
    respond(200, { report: partial, previous: { kpis: [] } });
    render(<QualityView />);
    expect(await screen.findByRole("list", { name: "Indicadores" })).toBeTruthy();
    expect(screen.getByText("Nenhuma falha neste relatório.")).toBeTruthy();
    expect(screen.getByText(/Sem varredura de limiar/)).toBeTruthy();
  });

  it("shows a safe message instead of a blank page when the data has an unexpected shape", async () => {
    const spy = vi.spyOn(console, "error").mockImplementation(() => {});
    respond(200, { report: { ...report, kpis: [null] }, previous: null });
    render(<QualityView />);
    expect((await screen.findByRole("alert")).textContent).toMatch(/Não foi possível mostrar este relatório/);
    spy.mockRestore();
  });
});
