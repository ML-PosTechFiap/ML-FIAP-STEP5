// @vitest-environment jsdom
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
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
      expect(text).toContain(`${pct(part.f1_macro.value)} (IC95% por grupo ${pct(part.f1_macro.low)} a ${pct(part.f1_macro.high)})`);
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

  it("gives each row a unique letter and leaves the external set without one, as the README does", () => {
    render(<HonestEvaluation report={report} />);
    const heads = screen.getAllByRole("rowheader").map((cell) => cell.textContent ?? "");
    expect(heads[0]).toMatch(/^\(a\) Split antigo/);
    expect(heads[1]).toMatch(/^\(b\) Split sem vazamento/);
    expect(heads[2]).toMatch(/^\(c\) Subconjunto difícil/);
    expect(heads[3]).toMatch(/^Conjunto externo/);
    const letters = heads.map((text) => /^\((\w)\)/.exec(text)?.[1]).filter(Boolean);
    expect(new Set(letters).size).toBe(letters.length);
  });

  it("says the interval is per group and shows how many groups, when the report says so", () => {
    render(<HonestEvaluation report={report} />);
    const row = screen.getByRole("row", { name: /Split sem vazamento/ });
    expect(row.textContent).toContain("IC95% por grupo");
    expect(row.textContent).toContain(`(${evaluation.leak_free.n_groups} grupos)`);
    const changed = structuredClone(report);
    changed.champion.evaluation!.leak_free.unit = "row";
    delete changed.champion.evaluation!.leak_free.n_groups;
    cleanup();
    render(<HonestEvaluation report={changed} />);
    expect(screen.getByRole("row", { name: /Split sem vazamento/ }).textContent).toContain("IC95% por chamado");
  });

  it("ignores null n_groups without rendering '(null grupos)'", () => {
    const changed = structuredClone(report);
    changed.champion.evaluation!.leak_free.n_groups = null;
    changed.champion.evaluation!.old_split.n_groups = null;
    render(<HonestEvaluation report={changed} />);
    expect(screen.getByTestId("valid-number").textContent).not.toContain("null grupos");
    expect(screen.getByRole("row", { name: /Split sem vazamento/ }).textContent).not.toContain("null grupos");
  });

  it("shows an alert and badge when a confidence interval is incoherent", async () => {
    const changed = structuredClone(report);
    changed.champion.evaluation!.hard_subset.f1_macro = { value: 0.7, low: 0.8, high: 0.75 };
    const { container } = render(<HonestEvaluation report={changed} />);
    expect(screen.getByRole("alert").textContent).toMatch(/Intervalo de confiança incoerente/);
    expect(screen.getByText("IC incoerente")).toBeTruthy();
    expect(await violations(container)).toEqual([]);
  });

  it.each([
    ["a part without f1_macro", (r: ClassifierReport) => { delete (r.champion.evaluation!.hard_subset as { f1_macro?: unknown }).f1_macro; }],
    ["a null part", (r: ClassifierReport) => { (r.champion.evaluation as unknown as Record<string, unknown>).leak_free = null; }],
    ["a text instead of a number", (r: ClassifierReport) => { (r.champion.evaluation!.old_split.f1_macro as unknown as { value: string }).value = "0,5"; }],
    ["no external field", (r: ClassifierReport) => { delete (r.champion.evaluation as unknown as Record<string, unknown>).external; }],
  ])("shows a friendly error instead of crashing on a malformed report (%s)", async (_name, damage) => {
    const broken = structuredClone(report);
    damage(broken);
    const { container } = render(<HonestEvaluation report={broken} />);
    expect(screen.getByRole("alert").textContent).toMatch(/Não foi possível ler a avaliação/);
    expect(screen.queryByRole("table")).toBeNull();
    expect(await violations(container)).toEqual([]);
  });

  it("keeps AA contrast (4.5:1) for the text colours used on this screen", () => {
    const css = readFileSync(resolve(__dirname, "../index.css"), "utf8");
    const token = (name: string) => /#[0-9a-f]{6}/i.exec(css.match(new RegExp(`--color-${name}:\\s*([^;]+);`))![1])![0];
    const luminance = (hex: string) => {
      const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255).map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    const ratio = (a: string, b: string) => {
      const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
      return (hi + 0.05) / (lo + 0.05);
    };
    const pairs: [string, string][] = [["ink", "surface"], ["ink-2", "surface"], ["ink-2", "canvas"], ["ok", "ok-soft"], ["accent", "surface"]];
    for (const [fg, bg] of pairs) expect(ratio(token(fg), token(bg)), `${fg} on ${bg}`).toBeGreaterThanOrEqual(4.5);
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
