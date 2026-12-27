"""Model card and data card generated only from versioned artifacts (no clock, no network, no LLM).

Inputs (all in git): the classifier report (tests/fixtures/classifier_report.sample.json), the end-to-end RAG
quality report (tests/fixtures/quality_report.sample.json) and the threshold calibration set
(data/eval/threshold_calibration.json). Every number printed comes from one of them; the date is the one stored in
the classifier report, never "now", so two runs give identical bytes. The classifier report is the snapshot of the
real training run described in the README ("Avaliação honesta"); the quality report declares its own is_sample flag,
which the cards print as is.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.config import ROOT

CLASSIFIER_REPORT = ROOT / "tests" / "fixtures" / "classifier_report.sample.json"
QUALITY_REPORT = ROOT / "tests" / "fixtures" / "quality_report.sample.json"
CALIBRATION_SET = ROOT / "data" / "eval" / "threshold_calibration.json"
MODEL_CARD = ROOT / "docs" / "model-card.md"
DATA_CARD = ROOT / "docs" / "data-card.md"


@dataclass(frozen=True)
class Artifacts:
    classifier: dict
    quality: dict
    calibration: dict

    @classmethod
    def load(
        cls, classifier: Path = CLASSIFIER_REPORT, quality: Path = QUALITY_REPORT, calibration: Path = CALIBRATION_SET
    ) -> Artifacts:
        def read(path: Path) -> dict:
            return json.loads(path.read_text(encoding="utf-8"))

        return cls(read(classifier), read(quality), read(calibration))


def num(value: float, digits: int = 4) -> str:
    """Brazilian decimal comma, fixed digits: 0.2812 -> '0,2812'."""
    return f"{value:.{digits}f}".replace(".", ",")


def pct(value: float) -> str:
    return f"{value * 100:.1f}".replace(".", ",") + "%"


def interval(metric: dict) -> str:
    return f"{num(metric['value'])} (IC95% {num(metric['low'])} a {num(metric['high'])})"


def _evaluation_rows(evaluation: dict) -> list[str]:
    names = [
        ("old_split", "Split antigo (com vazamento de quase-duplicatas)"),
        ("leak_free", "Split sem vazamento (teste)"),
        ("hard_subset", "Subconjunto difícil (sem vizinho >= 0,85 no treino)"),
        ("external", "Conjunto externo escrito à mão"),
    ]
    rows = ["| Avaliação | n | F1 macro | Acurácia | ECE |", "|---|---|---|---|---|"]
    for key, label in names:
        part = evaluation[key]
        rows.append(
            f"| {label} | {part['n']} | {interval(part['f1_macro'])} | {interval(part['accuracy'])} "
            f"| {interval(part['ece'])} |"
        )
    return rows


def provenance(a: Artifacts) -> str:
    """Where the numbers come from, in one blockquote shared by both cards."""
    q = a.quality
    return (
        f"> **Proveniência:** números do relatório da execução real de {a.classifier['generated_at']} "
        '(README, seção "Avaliação honesta"), versionados como snapshot em `tests/fixtures`; '
        "não regenerados por este PR. "
        f"Relatório de qualidade do RAG: `is_sample={str(q['is_sample']).lower()}`, "
        f"`generated_at={q['generated_at']}`."
    )


def render_model_card(a: Artifacts) -> str:
    c, q = a.classifier, a.quality
    champion, baseline, old = c["champion"], c["baseline"], c["old_split_champion"]
    ev = champion["evaluation"]
    old_ev = old["evaluation"]
    leaked = old_ev["old_split"]["f1_macro"]["value"]
    honest = old_ev["leak_free"]["f1_macro"]["value"]
    external = ev["external"]
    cfg = q["config"]
    holdout_set = q["datasets"]["holdout90"]
    holdout = holdout_set["metrics"]
    internal_set = q["datasets"]["internal65"]
    internal = internal_set["metrics"]
    kpis = {(k["dataset"], k["id"]): k for k in q["kpis"]}
    lines = [
        "# Model card: triagem de chamados e copiloto RAG",
        "",
        "> Gerado por `scripts/generate_model_card.py` a partir de artefatos versionados "
        "(`tests/fixtures/classifier_report.sample.json`, `tests/fixtures/quality_report.sample.json`, "
        "`data/eval/threshold_calibration.json`). Não edite à mão: `--check` falha no CI se houver divergência.",
        provenance(a),
        f"> Classificador: schema {c['schema_version']}, seed {c['seed']}.",
        "",
        "## Uso previsto",
        "",
        "- Triagem: sugerir a fila (`queue`) de um chamado de suporte em inglês e decidir se ele é técnico "
        "(vai ao RAG) ou não (vai a uma equipe).",
        "- Copiloto `/chat`: responder dúvidas técnicas **apenas** com trechos do manual indexado, citando a página.",
        "- Apoio ao atendente: a decisão final é humana; o modelo não fecha chamado nem responde ao cliente sozinho.",
        "",
        "## Fora de escopo",
        "",
        "- Decisões automáticas sobre pessoas, cobrança ou crédito.",
        "- Idiomas diferentes do inglês (o treino filtra `en`) e produtos que não estão no manual.",
        "- Perguntas de domínio vizinho (outras tecnologias de rede): o guardrail as recusa; este card só o cita.",
        "- Uso comercial dos dados de treino (licença CC BY-NC 4.0, ver `docs/data-card.md`).",
        "",
        "## Modelo",
        "",
        f"- Campeão: `{champion['name']}` (calibração {champion['calibration_method']}), escolhido só com "
        f"validação cruzada agrupada do treino: {c['champion_rule']}.",
        f"- Baseline: `{baseline['name']}` com F1 macro {num(baseline['f1_macro'])} no mesmo teste.",
        f"- Candidatos avaliados: {len(c['candidates'])}. Treino: {c['n_train']} chamados; teste: {c['n_test']}.",
        f"- Roteamento: segunda classe técnica entra quando a probabilidade calibrada >= "
        f"{num(c['routing']['top2_min_probability'], 2)}.",
        "",
        "## Métricas com intervalo de confiança",
        "",
        f"Bootstrap por grupo de quase-duplicatas, {ev['leak_free']['resamples']} reamostragens, "
        f"seed {ev['leak_free']['seed']}.",
        "",
        *_evaluation_rows(ev),
        "",
        f"Acurácia técnico vs não técnico no teste: {num(champion['technical_accuracy'])}. "
        f"ECE antes/depois da calibração: {num(champion['ece_before'])} / {num(champion['ece_after'])}.",
        "",
        "## Limitações honestas",
        "",
        f"- **O F1 macro de {num(leaked)} era vazamento.** No split antigo, quase-duplicatas caíam no treino e no "
        f"teste. Com o split por grupos, o mesmo modelo (`{old['name']}`) cai para {num(honest)}; "
        f"o valor honesto é o do split sem vazamento.",
        f"- **Generalização externa fraca:** F1 macro {interval(external['f1_macro'])} e acurácia "
        f"{interval(external['accuracy'])} em {external['n']} chamados escritos à mão "
        f"(similaridade máxima com o treino {num(external['max_similarity_to_train'], 4)}). "
        "O classificador não deve ser tratado como pronto para produção.",
        f"- Quase-duplicatas inflam o resultado: acurácia {num(c['near_duplicates'][0]['accuracy'])} nos chamados com "
        f"vizinho >= 0,95 no treino ({pct(c['near_duplicates'][0]['share'])} do teste) contra "
        f"{num(c['near_duplicates'][2]['accuracy'])} nos sem vizinho próximo.",
        f"- O campeão do split antigo (`{old['name']}`) foi trocado: {'sim' if c['champion_changed'] else 'não'}.",
        "- Intervalos largos: poucos grupos independentes; não afirme diferença entre modelos sem teste pareado.",
        "",
        "## Copiloto RAG (relatório ponta a ponta)",
        "",
        f"Configuração: manual `{cfg['manual']}`, chunk {cfg['chunk_size']}/{cfg['chunk_overlap']}, "
        f"top_k {cfg['top_k']}, limiar de evidência calibrado {num(cfg['relevance_threshold'], 2)}, "
        f"embeddings `{cfg['embedding_model']}`, respondedor `{cfg['answerer']}` (offline, sem LLM pago), "
        f"{cfg['bootstrap_resamples']} reamostragens.",
        "",
        "| Conjunto | Métrica | Valor | n | IC95% | Meta | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for (dataset, _), k in sorted(kpis.items()):
        target = f"{k['target']['op']} {num(k['target']['value'], 2)}" if k["target"] else "informativo"
        ci = f"{num(k['ci95'][0])} a {num(k['ci95'][1])}" if k["ci95"] else "n/d"
        value = num(k["value"]) if k["value"] is not None else "n/d"
        lines.append(f"| {dataset} | {k['label']} | {value} | {k['n']} | {ci} | {target} | {k['status']} |")
    reasons = ", ".join(sorted({f["reason"] for f in q["failures"]}))
    calibration = Counter((i["split"], i["label"]) for i in a.calibration["items"])
    lines += [
        "",
        f"Conjunto interno de {internal_set['n_manual']} perguntas: answer_hit {num(internal['answer_hit'])}, "
        f"MRR {num(internal['mrr'])}. Holdout cego: {holdout_set['n_manual']} perguntas do manual, "
        f"{holdout_set['n_out_of_scope']} fora de escopo, "
        f"recusa correta {num(holdout['correct_refusal'])}.",
        f"Limiar calibrado só no `dev` ({calibration[('dev', 'answerable')]} respondíveis e "
        f"{calibration[('dev', 'unanswerable')]} não respondíveis) e reportado no `test` "
        f"({calibration[('test', 'answerable')]} e {calibration[('test', 'unanswerable')]}).",
        f"Falhas registradas no relatório: {len(q['failures'])} (motivos: {reasons}).",
        "",
        "## Riscos",
        "",
        "- Fila errada leva o chamado à equipe errada: mantenha revisão humana.",
        "- Respostas do RAG podem citar o trecho errado (`page_not_in_top_k`, `wrong_evidence`).",
        "- Texto recuperado e texto do usuário são dados não confiáveis (injeção de prompt): os guardrails de "
        "injeção, PII e domínio vizinho existem e são avaliados à parte; este card apenas os cita.",
        "",
    ]
    return "\n".join(lines)


def render_data_card(a: Artifacts) -> str:
    c, q = a.classifier, a.quality
    split = c["split"]
    ext = c["champion"]["evaluation"]["external"]
    dup = c["near_duplicates"]
    inputs = {i["name"]: i for i in q["inputs"]}
    per_class = c["per_class"]
    lines = [
        "# Data card: chamados de suporte e manual",
        "",
        "> Gerado por `scripts/generate_model_card.py` a partir de artefatos versionados. Não edite à mão.",
        provenance(a),
        "",
        "## Dados",
        "",
        "- Treino/teste: dataset público `Tobi-Bueck/customer-support-tickets` (Hugging Face), filtrado para inglês, "
        "licença **CC BY-NC 4.0** (uso não comercial com atribuição). Os dados baixados não vão para o git.",
        f"- Alvo: `{c['target']}` ({len(per_class)} filas); {c['n_train']} chamados de treino e "
        f"{c['n_test']} de teste.",
        f"- Conjunto externo: {ext['n_total']} chamados escritos à mão para o projeto (CC0), "
        f"{ext['n_invalid']} inválidos, {ext['n_excluded_same_hash']} cópias exatas e "
        f"{ext['n_excluded_too_similar']} quase-cópias excluídas "
        f"(limite de similaridade {num(ext['similarity_limit'], 2)}).",
        f"- Manual: `{inputs['manual']['file']}` (sha256 `{inputs['manual']['sha256']}`).",
        f"- Avaliação do RAG: conjunto interno de {inputs['internal65']['n']} perguntas, holdout cego de "
        f"{inputs['holdout90']['n']} e {inputs['followup']['n']} perguntas de seguimento "
        f"(hashes sha256 no relatório `quality_report`).",
        "",
        "## Split sem vazamento e grupos de quase-duplicatas",
        "",
        f"- Método: {split['method']}.",
        f"- Limiar de deduplicação: similaridade de cosseno >= {num(split['dedup_threshold'], 2)}.",
        f"- Grupos: {split['groups']} ({split['singletons']} unitários); maior grupo com {split['largest_group']} "
        f"chamados ({pct(split['largest_share'])}).",
        f"- Grupos que cruzam treino e teste: **{split['groups_crossing_train_test']}**.",
        f"- Split antigo: {split['n_old_train']} treino / {split['n_old_test']} teste; "
        f"subconjunto difícil: {split['n_hard_subset']} chamados.",
        "",
        "| Similaridade com o treino | Chamados do teste | Parcela | Acurácia |",
        "|---|---|---|---|",
    ]
    for row in dup:
        lines.append(
            f"| {row['nearest_train_similarity']} | {row['tickets']} | {pct(row['share'])} | {num(row['accuracy'])} |"
        )
    lines += [
        "",
        "## Distribuição por fila (teste)",
        "",
        "| Fila | Técnica | Suporte | F1 |",
        "|---|---|---|---|",
    ]
    for row in per_class:
        lines.append(
            f"| {row['label']} | {'sim' if row['technical'] else 'não'} | {row['support']} | {num(row['f1'])} |"
        )
    lines += [
        "",
        "## PII e LGPD",
        "",
        "- O texto do usuário passa por mascaramento de PII (CPF, e-mail, telefone, tokens) antes do pipeline e dos "
        "logs; o conteúdo bruto não é registrado. Detalhes em `docs/lgpd/privacy-by-design.md`.",
        "- Este card e o model card não contêm texto de chamados nem dados pessoais: só contagens e métricas "
        "(teste automatizado verifica).",
        "- O dataset é público e sintético/anonimizado pelo autor; ainda assim, trate-o como dado não confiável.",
        "",
        "## Limitações dos dados",
        "",
        f"- Só inglês; {split['singletons']} dos {split['groups']} grupos são unitários, o resto é repetitivo.",
        f"- Conjunto externo pequeno ({ext['n_total']}): intervalos largos.",
        "- Manual único (um produto): o copiloto não generaliza para outros manuais sem nova avaliação.",
        "",
    ]
    return "\n".join(lines)


def render_all(a: Artifacts) -> dict[Path, str]:
    return {MODEL_CARD: render_model_card(a), DATA_CARD: render_data_card(a)}
