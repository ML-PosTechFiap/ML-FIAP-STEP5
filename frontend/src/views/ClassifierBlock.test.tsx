// @vitest-environment jsdom
import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import fixture from "../../../tests/fixtures/classifier_report.sample.json";
import type { ClassifierReport } from "../lib/api";
import { ClassifierBlock } from "./ClassifierBlock";

const report = fixture as unknown as ClassifierReport;
const previous: ClassifierReport = {
  ...report,
  generated_at: "2026-01-01T10:00:00+00:00",
  champion: { ...report.champion, name: "tfidf_logreg", f1_macro: report.champion.f1_macro - 0.1, accuracy: report.champion.accuracy - 0.1 },
  technical: { ...report.technical, accuracy: report.technical.accuracy - 0.05 },
};

function respond(code: number, body: unknown) {
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(body), { status: code })));
}

beforeEach(() => vi.unstubAllGlobals());
afterEach(cleanup);

describe("ClassifierBlock", () => {
  it("shows loading, then the metrics, the delta against the previous report and the per-class table", async () => {
    respond(200, { report, previous });
    render(<ClassifierBlock />);
    expect(screen.getByRole("status").textContent).toMatch(/Carregando/);
    const metrics = await screen.findByRole("list", { name: "Indicadores do classificador" });
    expect(within(metrics).getAllByRole("listitem")).toHaveLength(3);
    expect(within(metrics).getAllByText(/\+10,0 p\.p\./)).toHaveLength(2); // F1 macro and exact accuracy
    expect(within(metrics).getByText(/\+5,0 p\.p\./)).toBeTruthy();
    const table = screen.getByRole("table", { name: /Precisão, revocação e F1/ });
    expect(within(table).getAllByRole("row")).toHaveLength(report.per_class.length + 1);
    expect(screen.getByRole("table", { name: /Modelos candidatos/ })).toBeTruthy();
  });

  it("works without a previous report and says so", async () => {
    respond(200, { report, previous: null });
    render(<ClassifierBlock />);
    expect(await screen.findByText(/sem relatório anterior/)).toBeTruthy();
    expect(screen.queryByText(/Variação contra o relatório anterior/)).toBeNull();
  });

  it("explains a missing report (404) as a status, not an alert", async () => {
    respond(404, { detail: "Relatório do classificador não gerado: rode python -m src.ml.training.train." });
    render(<ClassifierBlock />);
    expect((await screen.findByText(/Ainda não há relatório do classificador/)).closest("[role=status]")).toBeTruthy();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("shows an alert for an invalid report (503) and for a network failure", async () => {
    respond(503, { detail: "Relatório do classificador inválido ou incompleto: gere de novo." });
    render(<ClassifierBlock />);
    expect((await screen.findByRole("alert")).textContent).toMatch(/inválido ou incompleto/);
    cleanup();
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new Error("down"))));
    render(<ClassifierBlock />);
    expect((await screen.findByRole("alert")).textContent).toMatch(/Não foi possível falar com a API/);
  });

  it("does not blank the screen for a 200 without the classifier data or with a broken table", async () => {
    respond(200, { report: { schema_version: "1.0" }, previous: null });
    render(<ClassifierBlock />);
    expect((await screen.findByRole("alert")).textContent).toMatch(/sem os dados/);
    cleanup();
    const spy = vi.spyOn(console, "error").mockImplementation(() => {});
    respond(200, { report: { ...report, per_class: [null] }, previous: null });
    render(<ClassifierBlock />);
    expect((await screen.findByRole("alert")).textContent).toMatch(/Não foi possível mostrar/);
    spy.mockRestore();
  });

  it("makes the scrollable tables keyboard reachable regions", async () => {
    respond(200, { report, previous: null });
    render(<ClassifierBlock />);
    await screen.findByRole("list", { name: "Indicadores do classificador" });
    const scrollable = screen.getAllByRole("region").filter((element) => element.className.includes("overflow-x-auto"));
    expect(scrollable).toHaveLength(3); // honest evaluation, per class, compared models
    for (const region of scrollable) {
      expect(region.getAttribute("tabindex")).toBe("0");
      expect(region.getAttribute("aria-label")).toBeTruthy();
    }
  });
});
