// @vitest-environment jsdom
import { cleanup, render, screen, within } from "@testing-library/react";
import axe from "axe-core";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import fixture from "../../../tests/fixtures/classifier_report.sample.json";
import type { ClassifierReport } from "../lib/api";
import { pct } from "../lib/labels";
import { ClassifierBlock } from "./ClassifierBlock";
import { HonestEvaluation } from "./HonestEvaluation";

const report = fixture as unknown as ClassifierReport;
const evaluation = report.champion.evaluation!;

function respond(code: number, body: unknown) {
  vi.stubGlobal("fetch", vi.fn(async () => new Response(JSON.stringify(body), { status: code })));
}

// jsdom has no layout, so the colour rules cannot run here.
async function violations(container: HTMLElement) {
  const result = await axe.run(container, { rules: { "color-contrast": { enabled: false } } });
  return result.violations.map((item) => `${item.id}: ${item.nodes.map((node) => node.html).join(" | ")}`);
}

beforeEach(() => vi.unstubAllGlobals());
afterEach(cleanup);

describe("HonestEvaluation", () => {
  it("shows the four F1 macro values with their 95% intervals, all read from the report", () => {
    render(<HonestEvaluation report={report} />);
    const table = screen.getByRole("table", { name: /intervalo de confiança de 95%/ });
    const body = within(table).getAllByRole("row").slice(1);
    const expected = [evaluation.old_split, evaluation.leak_free, evaluation.hard_subset, evaluation.external];
    expect(body).toHaveLength(4);
    body.forEach((row, index) => {
      const part = expected[index] as { n: number; f1_macro: { value: number; low: number; high: number } };
      const text = row.textContent ?? "";
      expect(text).toContain(`${pct(part.f1_macro.value)} (IC95% ${pct(part.f1_macro.low)} a ${pct(part.f1_macro.high)})`);
      expect(text).toContain(String(part.n));
    });
  });

  it("highlights (b) as the valid number and explains where the old number came from", () => {
    render(<HonestEvaluation report={report} />);
    const valid = screen.getByTestId("valid-number");
    expect(within(valid).getByText("Número válido")).toBeTruthy();
    expect(valid.textContent).toContain(pct(evaluation.leak_free.f1_macro.value));
    const oldValue = report.old_split_champion!.evaluation!.old_split.f1_macro.value.toFixed(3).replace(".", ",");
    expect(valid.textContent).toContain(`O ${oldValue} antigo vinha de tickets quase repetidos`);
    const rows = screen.getAllByRole("row");
    expect(within(rows[2]).getByText("válido")).toBeTruthy();
    expect(screen.queryAllByText("válido")).toHaveLength(1);
  });

  it("names the current champion and the one chosen on the old split when they differ", () => {
    render(<HonestEvaluation report={report} />);
    expect(screen.getByText(report.champion.name)).toBeTruthy();
    expect(screen.getByText(report.old_split_champion!.name)).toBeTruthy();
  });

  it("follows the report: other numbers on the file, other numbers on the screen", () => {
    const changed = structuredClone(report);
    changed.champion.name = "other_model";
    changed.champion.evaluation!.leak_free.f1_macro = { value: 0.4321, low: 0.4, high: 0.46 };
    render(<HonestEvaluation report={changed} />);
    expect(screen.getByTestId("valid-number").textContent).toContain("43,2%");
    expect(screen.getByText("other_model")).toBeTruthy();
  });

  it("says the external set is unavailable instead of inventing numbers", () => {
    const changed = structuredClone(report);
    changed.champion.evaluation!.external = { available: false };
    render(<HonestEvaluation report={changed} />);
    const row = screen.getByRole("row", { name: /Conjunto externo/ });
    expect(row.textContent).toContain("indisponível");
  });

  it("shows an empty state when the report has no honest evaluation (old schema)", () => {
    const old = structuredClone(report);
    delete old.champion.evaluation;
    render(<HonestEvaluation report={old} />);
    expect(screen.getByRole("status").textContent).toMatch(/não traz a avaliação sem vazamento/);
    expect(screen.queryByRole("table")).toBeNull();
  });

  it("has no axe violations (ready, empty and unavailable-external states)", async () => {
    const { container } = render(<HonestEvaluation report={report} />);
    expect(await violations(container)).toEqual([]);
    cleanup();
    const old = structuredClone(report);
    delete old.champion.evaluation;
    expect(await violations(render(<HonestEvaluation report={old} />).container)).toEqual([]);
    cleanup();
    const noExternal = structuredClone(report);
    noExternal.champion.evaluation!.external = { available: false };
    expect(await violations(render(<HonestEvaluation report={noExternal} />).container)).toEqual([]);
  });
});

describe("ClassifierBlock with the honest evaluation", () => {
  it("renders it from /demo/classifier and stays accessible", async () => {
    respond(200, { report, previous: null });
    const { container } = render(<ClassifierBlock />);
    await screen.findByTestId("valid-number");
    expect(await violations(container)).toEqual([]);
  });

  it("keeps the empty state (no report, 404) and the error state (503) free of axe violations", async () => {
    respond(404, { detail: "Relatório do classificador não gerado." });
    const first = render(<ClassifierBlock />);
    await screen.findByText(/Ainda não há relatório/);
    expect(await violations(first.container)).toEqual([]);
    cleanup();
    respond(503, { detail: "Relatório inválido." });
    const second = render(<ClassifierBlock />);
    await screen.findByRole("alert");
    expect(await violations(second.container)).toEqual([]);
  });
});
