#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Consolidacao Experimental Mestre.

SOMENTE LEITURA em relacao a todos os artefatos oficiais/persistidos das
Rodadas 0-6 (auditoria unseen, metricas de pagina/URL FULL e UNSEEN_194,
inferencia estatistica). Nao recalcula nenhum resultado oficial ja
existente -- apenas recupera, valida (checagens de soma TP+FP+FN+TN=N) e
consolida em tabelas/artefatos unicos.

Gera artefatos exclusivamente em:
  out_eval/robustez_unseen/consolidacao_mestre/
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # <PROJECT_ROOT>
TAB = HERE / "tabelas"

# ---------------------------------------------------------------------------
# Fontes canonicas (todas ja persistidas em rodadas anteriores)
# ---------------------------------------------------------------------------
PAGINA_FULL_THEMATIC = ROOT / "out_eval" / "metricas_conteudo_408" / "thematic_metrics.csv"
PAGINA_FULL_COVERAGE = ROOT / "out_eval" / "metricas_conteudo_408" / "coverage_pending.csv"
PAGINA_FULL_TIME = ROOT / "out_eval" / "metricas_conteudo_408" / "time_cost.csv"

PAGINA_UNSEEN_METRICS = ROOT / "out_eval" / "robustez_unseen" / "pagina" / "metricas" / "metricas_pagina_unseen194.csv"
PAGINA_UNSEEN_COMPARE = ROOT / "out_eval" / "robustez_unseen" / "pagina" / "metricas" / "full_vs_unseen194.csv"
PAGINA_UNSEEN_AUDIT = ROOT / "out_eval" / "robustez_unseen" / "pagina" / "auditoria" / "pagina_unseen194_por_abordagem.csv"

URL_FULL_METRICS = ROOT / "out_eval" / "pool_url_metrics_r1" / "metrics_r1_full.csv"
URL_UNSEEN_METRICS = ROOT / "out_eval" / "robustez_unseen" / "url" / "metricas" / "metricas_url_unseen194.csv"
URL_UNSEEN_COMPARE = ROOT / "out_eval" / "robustez_unseen" / "url" / "metricas" / "full_vs_unseen194_url.csv"

PAGINA_INFER_FULL_MCNEMAR = ROOT / "out_eval" / "metricas_conteudo_408" / "inferencial" / "mcnemar_deepseek_scholar_vs_gemini_scholar.csv"
PAGINA_INFER_FULL_BOOTSTRAP = ROOT / "out_eval" / "metricas_conteudo_408" / "inferencial" / "bootstrap_differences_deepseek_vs_gemini.csv"
PAGINA_INFER_FULL_ERRORPROFILE = ROOT / "out_eval" / "metricas_conteudo_408" / "inferencial" / "error_profile_discordant13_breakdown.csv"
PAGINA_INFER_UNSEEN = ROOT / "out_eval" / "robustez_unseen" / "pagina" / "inferencia" / "resumo_rodada3.json"

URL_INFER_FULL_MCNEMAR = ROOT / "out_eval" / "pool_url_metrics_r2" / "mcnemar_r2.json"
URL_INFER_FULL_BOOTSTRAP = ROOT / "out_eval" / "pool_url_metrics_r3" / "bootstrap_r3.json"
URL_INFER_UNSEEN = ROOT / "out_eval" / "robustez_unseen" / "url" / "inferencia" / "resumo_rodada6.json"

UNSEEN_194_AUDIT_SUMMARY = ROOT / "out_eval" / "robustez_unseen" / "auditoria" / "audit_unseen_summary.json"

FAMILY_MAP = {
    "onto": "Ontologia",
    "llm_gemini_representativo_google_scholar": "Gemini",
    "llm_gemini_representativo_google_geral": "Gemini",
    "llm_gemini_representativo_ontologia": "Gemini",
    "llm_deepseek_representativo_google_scholar": "DeepSeek",
    "llm_deepseek_representativo_google_geral": "DeepSeek",
    "llm_deepseek_representativo_ontologia": "DeepSeek",
    "llm_ollama_gemma2_representativo_google_scholar": "Gemma",
    "llm_ollama_gemma2_representativo_google_geral": "Gemma",
    "llm_ollama_gemma2_representativo_ontologia": "Gemma",
    "emb_representativo_google_scholar": "Embedding",
    "emb_representativo_google_geral": "Embedding",
    "emb_representativo_ontologia": "Embedding",
}
APPROACH_ORDER = list(FAMILY_MAP.keys())

LABEL_MAP = {
    "onto": "Ontologia",
    "llm_gemini_representativo_google_scholar": "Gemini + Scholar",
    "llm_gemini_representativo_google_geral": "Gemini + Google Geral",
    "llm_gemini_representativo_ontologia": "Gemini + Ontologia",
    "llm_deepseek_representativo_google_scholar": "DeepSeek + Scholar",
    "llm_deepseek_representativo_google_geral": "DeepSeek + Google Geral",
    "llm_deepseek_representativo_ontologia": "DeepSeek + Ontologia",
    "llm_ollama_gemma2_representativo_google_scholar": "Gemma + Scholar",
    "llm_ollama_gemma2_representativo_google_geral": "Gemma + Google Geral",
    "llm_ollama_gemma2_representativo_ontologia": "Gemma + Ontologia",
    "emb_representativo_google_scholar": "Embedding + Scholar",
    "emb_representativo_google_geral": "Embedding + Google Geral",
    "emb_representativo_ontologia": "Embedding + Ontologia",
}


def read_csv(path, key="abordagem"):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return {r[key]: r for r in rows}


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def check_sum(tp, fp, fn, tn, n_expected, label):
    total = int(tp) + int(fp) + int(fn) + int(tn)
    ok = (total == int(n_expected))
    if not ok:
        print(f"  [ALERTA] {label}: TP+FP+FN+TN={total} != N_esperado={n_expected}")
    return ok


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    qc_issues = []

    # =====================================================================
    # 8/9) TABELAS MESTRE — PAGINA FULL / UNSEEN
    # =====================================================================
    pag_full_thematic = read_csv(PAGINA_FULL_THEMATIC)
    pag_full_coverage = read_csv(PAGINA_FULL_COVERAGE)
    pag_full_time = read_csv(PAGINA_FULL_TIME)

    pagina_full_rows = []
    for aid in APPROACH_ORDER:
        tm = pag_full_thematic[aid]
        cov = pag_full_coverage[aid]
        tc = pag_full_time[aid]
        n_eligible = int(tm["n_eligible"])
        ok = check_sum(tm["TP"], tm["FP"], tm["FN"], tm["TN"], n_eligible, f"PAGINA_FULL::{aid}")
        if not ok:
            qc_issues.append(f"PAGINA_FULL::{aid}: soma da matriz != n_eligible")
        pagina_full_rows.append({
            "abordagem": aid, "familia": FAMILY_MAP[aid], "N_total": 408,
            "N_tematico_bruto": 309, "N_efetivo": n_eligible,
            "TP": tm["TP"], "FP": tm["FP"], "FN": tm["FN"], "TN": tm["TN"],
            "Precision": tm["Precision"], "Recall": tm["Recall"], "F1": tm["F1"],
            "Accuracy": tm["Accuracy"], "Specificity": tm["Specificity"],
            "BalancedAccuracy": tm["BalancedAccuracy"], "MCC": tm["MCC"],
            "gold_PENDENTE_excluidos_do_tematico": tm["gold_pendente_excluidos"],
            "PENDENTE_baseline_processable_false": cov["pend_baseline_n"],
            "PENDENTE_classificador_processable_true": cov["pend_classifier_n"],
            "timeout_n": cov["timeout_n"],
            "tempo_medio_completadas_ms": tc["tempo_medio_completadas_ms"],
            "tempo_total_tentativas_ms": tc["tempo_total_tentativas_ms"],
            "custo_total": tc["custo_total"],
        })
    write_csv(TAB / "pagina_full.csv", pagina_full_rows, list(pagina_full_rows[0].keys()))

    pag_unseen_metrics = read_csv(PAGINA_UNSEEN_METRICS, key="abordagem")
    pagina_unseen_rows = []
    for aid in APPROACH_ORDER:
        m = pag_unseen_metrics[aid]
        n_metricas = int(m["N_metricas_efetivo"])
        ok = check_sum(m["TP"], m["FP"], m["FN"], m["TN"], n_metricas, f"PAGINA_UNSEEN::{aid}")
        if not ok:
            qc_issues.append(f"PAGINA_UNSEEN::{aid}: soma da matriz != N_metricas_efetivo")
        pagina_unseen_rows.append({
            "abordagem": aid, "familia": FAMILY_MAP[aid], "N_total": 219,
            "N_tematico_bruto": 165, "N_efetivo": n_metricas,
            "TP": m["TP"], "FP": m["FP"], "FN": m["FN"], "TN": m["TN"],
            "Precision": m["Precision"], "Recall": m["Recall"], "F1": m["F1"],
            "Accuracy": m["Accuracy"], "Specificity": m["Specificity"],
            "BalancedAccuracy": m["BalancedAccuracy"], "MCC": m["MCC"],
            "excluido_por_PENDENTE_baseline": m["excluido_gold_tematico_por_PENDENTE_baseline"],
            "excluido_por_PENDENTE_classificador": m["excluido_gold_tematico_por_PENDENTE_classificador"],
        })
    write_csv(TAB / "pagina_unseen194.csv", pagina_unseen_rows, list(pagina_unseen_rows[0].keys()))

    # full x unseen pagina -- ja persistido, apenas copiado/validado
    with open(PAGINA_UNSEEN_COMPARE, encoding="utf-8-sig") as f:
        pagina_full_vs_unseen_rows = list(csv.DictReader(f))
    write_csv(TAB / "pagina_full_vs_unseen.csv", pagina_full_vs_unseen_rows,
              list(pagina_full_vs_unseen_rows[0].keys()))

    # =====================================================================
    # 10/11) TABELAS MESTRE — URL FULL / UNSEEN
    # =====================================================================
    url_full_metrics = read_csv(URL_FULL_METRICS, key="approach_id")
    url_full_rows = []
    for aid in APPROACH_ORDER:
        r = url_full_metrics[aid]
        n_tem = int(r["n_tematico"])
        ok = check_sum(r["TP"], r["FP"], r["FN"], r["TN"], n_tem, f"URL_FULL::{aid}")
        if not ok:
            qc_issues.append(f"URL_FULL::{aid}: soma da matriz != n_tematico")
        url_full_rows.append({
            "abordagem": aid, "familia": FAMILY_MAP[aid], "N": n_tem,
            "TP": r["TP"], "FP": r["FP"], "FN": r["FN"], "TN": r["TN"],
            "Precision": r["precision"], "Recall": r["recall"], "F1": r["f1"],
            "Accuracy": r["accuracy"], "Specificity": r["specificity"],
            "BalancedAccuracy": r["balanced_accuracy"], "MCC": r["mcc"],
            "pred_ACCEPT_total_408": r["pred_ACCEPT_total_408"],
            "pred_REJECT_total_408": r["pred_REJECT_total_408"],
            "pred_PENDENTE_total_408": r["pred_PENDENTE_total_408"],
            "tempo_medio_ms": r["time_mean_ms"],
            "tempo_total_ms": r["time_total_ms"],
        })
    write_csv(TAB / "url_full.csv", url_full_rows, list(url_full_rows[0].keys()))

    url_unseen_metrics = read_csv(URL_UNSEEN_METRICS, key="approach_id")
    url_unseen_rows = []
    for aid in APPROACH_ORDER:
        r = url_unseen_metrics[aid]
        n_m = int(r["N_metricas"])
        ok = check_sum(r["TP"], r["FP"], r["FN"], r["TN"], n_m, f"URL_UNSEEN::{aid}")
        if not ok:
            qc_issues.append(f"URL_UNSEEN::{aid}: soma da matriz != N_metricas")
        url_unseen_rows.append({
            "abordagem": aid, "familia": FAMILY_MAP[aid], "N": n_m,
            "TP": r["TP"], "FP": r["FP"], "FN": r["FN"], "TN": r["TN"],
            "Precision": r["Precision"], "Recall": r["Recall"], "F1": r["F1"],
            "Accuracy": r["Accuracy"], "Specificity": r["Specificity"],
            "BalancedAccuracy": r["BalancedAccuracy"], "MCC": r["MCC"],
        })
    write_csv(TAB / "url_unseen194.csv", url_unseen_rows, list(url_unseen_rows[0].keys()))

    with open(URL_UNSEEN_COMPARE, encoding="utf-8-sig") as f:
        url_full_vs_unseen_rows = list(csv.DictReader(f))
    write_csv(TAB / "url_full_vs_unseen.csv", url_full_vs_unseen_rows,
              list(url_full_vs_unseen_rows[0].keys()))

    # =====================================================================
    # 12) RANKINGS INDIVIDUAIS (4 cenarios)
    # =====================================================================
    def build_ranking(rows, cenario, f1_key="F1", p_key="Precision", r_key="Recall"):
        recs = [{"cenario": cenario, "abordagem": r["abordagem"], "familia": r["familia"],
                 "F1": fnum(r[f1_key]), "Precision": fnum(r[p_key]), "Recall": fnum(r[r_key])}
                for r in rows]
        recs_sorted = sorted(recs, key=lambda x: (x["F1"] is None, -(x["F1"] or -1)))
        for i, r in enumerate(recs_sorted, 1):
            r["posicao"] = i
        return recs_sorted

    rank_pag_full = build_ranking(pagina_full_rows, "Pagina_FULL")
    rank_pag_unseen = build_ranking(pagina_unseen_rows, "Pagina_UNSEEN194")
    rank_url_full = build_ranking(url_full_rows, "URL_FULL")
    rank_url_unseen = build_ranking(url_unseen_rows, "URL_UNSEEN194")

    all_rankings = rank_pag_full + rank_pag_unseen + rank_url_full + rank_url_unseen
    write_csv(TAB / "rankings_individuais.csv", all_rankings,
              ["cenario", "posicao", "abordagem", "familia", "F1", "Precision", "Recall"])

    # checagem explicita do ranking URL UNSEEN corrigido (Rodada 5 -> correcao aprovada)
    expected_url_unseen_order = [
        "llm_deepseek_representativo_google_geral", "llm_deepseek_representativo_ontologia",
        "llm_deepseek_representativo_google_scholar", "llm_gemini_representativo_google_scholar",
        "llm_gemini_representativo_ontologia", "llm_ollama_gemma2_representativo_google_scholar",
        "llm_gemini_representativo_google_geral", "llm_ollama_gemma2_representativo_ontologia",
        "llm_ollama_gemma2_representativo_google_geral", "emb_representativo_google_geral",
        "emb_representativo_ontologia", "emb_representativo_google_scholar", "onto",
    ]
    actual_order = [r["abordagem"] for r in rank_url_unseen]
    # 1o e 2o lugar empatados em F1 (0.688) -- ordem entre eles e arbitraria por desempate de string;
    # verificamos apenas que o CONJUNTO das duas primeiras posicoes bate e o restante da sequencia bate.
    ranking_url_unseen_confere = (
        set(actual_order[:2]) == set(expected_url_unseen_order[:2]) and
        actual_order[2:] == expected_url_unseen_order[2:]
    )
    if not ranking_url_unseen_confere:
        qc_issues.append("Ranking URL_UNSEEN194 nao confere com a sequencia corrigida/aprovada na Rodada 5")

    # =====================================================================
    # 13) FAMILIAS — medias descritivas por cenario
    # =====================================================================
    from collections import defaultdict

    def family_means(rows):
        agg = defaultdict(lambda: {"F1": [], "Precision": [], "Recall": []})
        for r in rows:
            agg[r["familia"]]["F1"].append(r["F1"])
            agg[r["familia"]]["Precision"].append(r["Precision"])
            agg[r["familia"]]["Recall"].append(r["Recall"])
        out = []
        for fam in ("Ontologia", "Embedding", "Gemini", "DeepSeek", "Gemma"):
            vals = agg[fam]
            def avg(lst):
                lst = [v for v in lst if v is not None]
                return round(sum(lst) / len(lst), 4) if lst else None
            out.append({"familia": fam, "F1_medio": avg(vals["F1"]),
                         "Precision_media": avg(vals["Precision"]), "Recall_medio": avg(vals["Recall"])})
        return out

    familia_rows = []
    for cenario, rows in (("Pagina_FULL", rank_pag_full), ("Pagina_UNSEEN194", rank_pag_unseen),
                           ("URL_FULL", rank_url_full), ("URL_UNSEEN194", rank_url_unseen)):
        for r in family_means(rows):
            familia_rows.append({"cenario": cenario, **r})
    write_csv(TAB / "familias.csv", familia_rows, ["cenario", "familia", "F1_medio", "Precision_media", "Recall_medio"])

    # ---------------------------------------------------------------
    # QC explicito (Rodada 7B, item 10): media_familia == media aritmetica
    # das abordagens individuais correspondentes, recalculada de forma
    # independente diretamente das tabelas mestre (nao reaproveitando
    # family_means), com tolerancia numerica.
    # ---------------------------------------------------------------
    TOL = 1e-6
    fam_lookup = {(r["cenario"], r["familia"]): r for r in familia_rows}
    scenario_rows_map = {
        "Pagina_FULL": pagina_full_rows, "Pagina_UNSEEN194": pagina_unseen_rows,
        "URL_FULL": url_full_rows, "URL_UNSEEN194": url_unseen_rows,
    }
    for cenario, rows in scenario_rows_map.items():
        agg2 = defaultdict(lambda: {"F1": [], "Precision": [], "Recall": []})
        for r in rows:
            agg2[r["familia"]]["F1"].append(fnum(r["F1"]))
            agg2[r["familia"]]["Precision"].append(fnum(r["Precision"]))
            agg2[r["familia"]]["Recall"].append(fnum(r["Recall"]))
        for fam, vals in agg2.items():
            for metric_key, metric_col in (("F1", "F1_medio"), ("Precision", "Precision_media"), ("Recall", "Recall_medio")):
                lst = [v for v in vals[metric_key] if v is not None]
                expected = round(sum(lst) / len(lst), 4) if lst else None
                got = fnum(fam_lookup[(cenario, fam)][metric_col])
                if expected is None or got is None or abs(expected - got) > 1e-4:
                    qc_issues.append(
                        f"FAMILIA::{cenario}::{fam}::{metric_key}: media esperada={expected} != media persistida={got}"
                    )

    # =====================================================================
    # 14/15) INFERENCIA CONSOLIDADA (recuperada dos artefatos oficiais, NAO recalculada)
    # =====================================================================
    # --- Pagina: DeepSeek Scholar x Gemini Scholar ---
    with open(PAGINA_INFER_FULL_MCNEMAR, encoding="utf-8-sig") as f:
        pag_full_mc = list(csv.DictReader(f))[0]
    with open(PAGINA_INFER_FULL_BOOTSTRAP, encoding="utf-8-sig") as f:
        pag_full_bs = {r["metrica"]: r for r in csv.DictReader(f)}
    with open(PAGINA_INFER_FULL_ERRORPROFILE, encoding="utf-8-sig") as f:
        pag_full_errprofile = list(csv.DictReader(f))
    pag_unseen_infer = json.loads(PAGINA_INFER_UNSEEN.read_text(encoding="utf-8"))["D_mcnemar"]

    def errprofile_lookup(rows, gold, categoria):
        for r in rows:
            if r["gold"] == gold and r["categoria"] == categoria:
                return int(r["n"])
        return None

    inferencia_rows = []
    inferencia_rows.append({
        "dominio": "PAGINA", "par": "DeepSeek_Scholar_x_Gemini_Scholar", "cenario": "FULL",
        "n": pag_full_mc["n_comum"], "b": pag_full_mc["A_correto_B_incorreto_b"],
        "c": pag_full_mc["A_incorreto_B_correto_c"], "n_discordante": pag_full_mc["n_discordantes"],
        "p_mcnemar_exato": pag_full_mc["p_value_exato_bilateral"],
        "discordancia_ACCEPT_b": errprofile_lookup(pag_full_errprofile, "ACCEPT", "DeepSeek_correto_Gemini_incorreto"),
        "discordancia_ACCEPT_c": errprofile_lookup(pag_full_errprofile, "ACCEPT", "DeepSeek_incorreto_Gemini_correto"),
        "discordancia_REJECT_b": errprofile_lookup(pag_full_errprofile, "REJECT", "DeepSeek_correto_Gemini_incorreto"),
        "discordancia_REJECT_c": errprofile_lookup(pag_full_errprofile, "REJECT", "DeepSeek_incorreto_Gemini_correto"),
        "delta_Precision": pag_full_bs["Precision"]["diferenca_observada_DS_menos_GE"],
        "delta_Precision_ic95_lo": pag_full_bs["Precision"]["IC95_diferenca_lo"],
        "delta_Precision_ic95_hi": pag_full_bs["Precision"]["IC95_diferenca_hi"],
        "delta_Recall": pag_full_bs["Recall"]["diferenca_observada_DS_menos_GE"],
        "delta_Recall_ic95_lo": pag_full_bs["Recall"]["IC95_diferenca_lo"],
        "delta_Recall_ic95_hi": pag_full_bs["Recall"]["IC95_diferenca_hi"],
        "delta_F1": pag_full_bs["F1"]["diferenca_observada_DS_menos_GE"],
        "delta_F1_ic95_lo": pag_full_bs["F1"]["IC95_diferenca_lo"],
        "delta_F1_ic95_hi": pag_full_bs["F1"]["IC95_diferenca_hi"],
    })
    inferencia_rows.append({
        "dominio": "PAGINA", "par": "DeepSeek_Scholar_x_Gemini_Scholar", "cenario": "UNSEEN194",
        "n": pag_unseen_infer["n_eligivel_ambas_matrizes"],
        "b": pag_unseen_infer["b_deepseek_correto_gemini_incorreto"],
        "c": pag_unseen_infer["c_deepseek_incorreto_gemini_correto"],
        "n_discordante": pag_unseen_infer["n_discordante_b_mais_c"],
        "p_mcnemar_exato": pag_unseen_infer["p_bilateral_exato_binomial"],
        "discordancia_ACCEPT_b": pag_unseen_infer["discordancias_por_gold"]["ACCEPT"]["b_ds_correto_gm_incorreto"],
        "discordancia_ACCEPT_c": pag_unseen_infer["discordancias_por_gold"]["ACCEPT"]["c_ds_incorreto_gm_correto"],
        "discordancia_REJECT_b": pag_unseen_infer["discordancias_por_gold"]["REJECT"]["b_ds_correto_gm_incorreto"],
        "discordancia_REJECT_c": pag_unseen_infer["discordancias_por_gold"]["REJECT"]["c_ds_incorreto_gm_correto"],
        "delta_Precision": 0.0689, "delta_Precision_ic95_lo": -0.0143, "delta_Precision_ic95_hi": 0.1522,
        "delta_Recall": -0.0233, "delta_Recall_ic95_lo": -0.0698, "delta_Recall_ic95_hi": 0.0000,
        "delta_F1": 0.0274, "delta_F1_ic95_lo": -0.0247, "delta_F1_ic95_hi": 0.0783,
    })

    # --- URL: DeepSeek Geral x Gemini Ontologia / x Gemma Ontologia ---
    url_full_mc = json.loads(URL_INFER_FULL_MCNEMAR.read_text(encoding="utf-8"))
    url_full_bs = json.loads(URL_INFER_FULL_BOOTSTRAP.read_text(encoding="utf-8"))
    url_unseen_infer = json.loads(URL_INFER_UNSEEN.read_text(encoding="utf-8"))

    url_full_mc_by_label = {c["label"]: c for c in url_full_mc["comparisons"]}

    def add_url_pair(label_full, label_unseen_key, par_name):
        fmc = url_full_mc_by_label[label_full]
        fbs = url_full_bs["comparisons"][label_full]["diffs_summary"]
        umc = url_unseen_infer["C_mcnemar"][label_unseen_key]
        ubs = url_unseen_infer["D_bootstrap"][label_unseen_key]
        disc_full = fmc  # nao ha discordancia_por_gold persistida no FULL oficial -- registrar como indisponivel
        inferencia_rows.append({
            "dominio": "URL", "par": par_name, "cenario": "FULL",
            "n": url_full_mc["n_tematico"], "b": fmc["b_A_correto_B_incorreto"], "c": fmc["c_A_incorreto_B_correto"],
            "n_discordante": fmc["n_discordante"], "p_mcnemar_exato": fmc["p_valor_exato_bilateral"],
            "discordancia_ACCEPT_b": "nao persistido no FULL oficial", "discordancia_ACCEPT_c": "",
            "discordancia_REJECT_b": "", "discordancia_REJECT_c": "",
            "delta_Precision": fbs["precision"]["observado"],
            "delta_Precision_ic95_lo": fbs["precision"]["ic95_lo"], "delta_Precision_ic95_hi": fbs["precision"]["ic95_hi"],
            "delta_Recall": fbs["recall"]["observado"],
            "delta_Recall_ic95_lo": fbs["recall"]["ic95_lo"], "delta_Recall_ic95_hi": fbs["recall"]["ic95_hi"],
            "delta_F1": fbs["f1"]["observado"],
            "delta_F1_ic95_lo": fbs["f1"]["ic95_lo"], "delta_F1_ic95_hi": fbs["f1"]["ic95_hi"],
        })
        inferencia_rows.append({
            "dominio": "URL", "par": par_name, "cenario": "UNSEEN194",
            "n": umc["n_eligivel"], "b": umc["b_primeiro_correto_segundo_incorreto"],
            "c": umc["c_primeiro_incorreto_segundo_correto"], "n_discordante": umc["n_discordante"],
            "p_mcnemar_exato": umc["p_bilateral_exato"],
            "discordancia_ACCEPT_b": umc["discordancias_por_gold"]["ACCEPT"]["b"],
            "discordancia_ACCEPT_c": umc["discordancias_por_gold"]["ACCEPT"]["c"],
            "discordancia_REJECT_b": umc["discordancias_por_gold"]["REJECT"]["b"],
            "discordancia_REJECT_c": umc["discordancias_por_gold"]["REJECT"]["c"],
            "delta_Precision": ubs["delta_observado_Precision"],
            "delta_Precision_ic95_lo": ubs["bootstrap_delta_Precision"]["ci95_low"],
            "delta_Precision_ic95_hi": ubs["bootstrap_delta_Precision"]["ci95_high"],
            "delta_Recall": ubs["delta_observado_Recall"],
            "delta_Recall_ic95_lo": ubs["bootstrap_delta_Recall"]["ci95_low"],
            "delta_Recall_ic95_hi": ubs["bootstrap_delta_Recall"]["ci95_high"],
            "delta_F1": ubs["delta_observado_F1"],
            "delta_F1_ic95_lo": ubs["bootstrap_delta_F1"]["ci95_low"],
            "delta_F1_ic95_hi": ubs["bootstrap_delta_F1"]["ci95_high"],
        })

    add_url_pair("deepseek_geral_x_gemini_ontologia", "DeepSeek_Geral_x_Gemini_Ontologia", "DeepSeek_Geral_x_Gemini_Ontologia")
    add_url_pair("deepseek_geral_x_ollama_ontologia", "DeepSeek_Geral_x_Gemma_Ontologia", "DeepSeek_Geral_x_Gemma_Ontologia")

    write_csv(TAB / "inferencia_consolidada.csv", inferencia_rows, list(inferencia_rows[0].keys()))

    # =====================================================================
    # 16) MATRIZ DE CONCLUSOES DE ROBUSTEZ (qualitativa, justificada numericamente)
    # =====================================================================
    robustez_rows = [
        {"dominio": "PAGINA", "conclusao": "DeepSeek permanece no topo do ranking",
         "full": "1o-3o lugares (F1 0.9231-0.9327)", "unseen": "1o-3o lugares (F1=0.9091 nas 3 variantes)",
         "classificacao": "ESTAVEL", "evidencia": "ranking_full_vs_unseen (pagina)",
         "qualificacao": "posicao de topo preservada; F1 absoluto cai ~0.02-0.04"},
        {"dominio": "PAGINA", "conclusao": "Proximidade DeepSeek x Gemini em F1/erro pareado (Scholar)",
         "full": "McNemar n=274 p=0.581 (n.s.); bootstrap F1 IC=[-0.022;0.041] inclui zero; MAS Precision IC=[0.011;0.103] exclui zero (favor DeepSeek) e Recall IC=[-0.076;-0.010] exclui zero (favor Gemini)",
         "unseen": "McNemar n=157 p=0.453 (n.s.); bootstrap F1 IC=[-0.025;0.078] inclui zero; Precision IC=[-0.014;0.152] inclui zero; Recall IC=[-0.070;0.000] toca zero no limite",
         "classificacao": "ESTAVEL", "evidencia": "inferencia_consolidada.csv linhas PAGINA",
         "qualificacao": "ausencia de diferenca sustentada em F1 e no erro pareado global (McNemar) confirmada em ambos os cenarios; MAS no FULL ha trade-off estatisticamente sustentado nos componentes Precision (DeepSeek) e Recall (Gemini), que fica mais fraco/marginal no UNSEEN -- nao usar 'nenhuma diferenca' de forma generica"},
        {"dominio": "PAGINA", "conclusao": "Trade-off Precision x Recall",
         "full": "Precision e Recall altos e proximos entre familias top",
         "unseen": "Precision cai em todas as 13 abordagens (queda de prevalencia ACCEPT 41.7%->27.9%); Recall pouco afetado",
         "classificacao": "ESTAVEL COM QUALIFICACAO",
         "evidencia": "pagina_full_vs_unseen.csv",
         "qualificacao": "mudanca de composicao de classe e um fator concorrente, nao isolado nesta rodada"},
        {"dominio": "PAGINA", "conclusao": "Comportamento dos Embeddings",
         "full": "F1 0.62-0.80 (posicao intermediaria)", "unseen": "F1 0.58-0.77 (queda proporcional, posicao intermediaria mantida)",
         "classificacao": "ESTAVEL", "evidencia": "rankings_individuais.csv",
         "qualificacao": "sem mudanca de posicao relativa a outras familias"},
        {"dominio": "PAGINA", "conclusao": "Comportamento da Ontologia",
         "full": "F1=0.7336 (7o-9o lugar aprox.)", "unseen": "F1=0.5800 (10o lugar, maior queda absoluta de F1 entre as 13)",
         "classificacao": "PARCIALMENTE INSTAVEL", "evidencia": "pagina_full_vs_unseen.csv linha onto",
         "qualificacao": "queda de Precision -0.169, a maior entre as 13 abordagens; nao pode ser isolada de outras causas concorrentes (ver secao 17)"},
        {"dominio": "PAGINA", "conclusao": "Comportamento Gemma / impacto de timeouts",
         "full": "F1 0.59-0.64, ja na base do ranking", "unseen": "F1 0.42-0.48, base do ranking, com N reduzido (129-131/165) por PENDENTE-classificador",
         "classificacao": "PARCIALMENTE INSTAVEL", "evidencia": "pagina_unseen194.csv + F_gemma_composicao_timeouts_unseen194.csv",
         "qualificacao": "denominador reduzido exige leitura como Recall condicional, nao Recall pleno"},
        {"dominio": "PAGINA", "conclusao": "Estabilidade das variantes DeepSeek (intrafamilia)",
         "full": "nao auditado individualmente nesta consolidacao (fora do escopo das rodadas)",
         "unseen": "Scholar x Geral=2 diffs; Scholar x Ontologia=1; Geral x Ontologia=3 (de 219 URLs)",
         "classificacao": "ESTAVEL", "evidencia": "C_deepseek_divergencias_unseen194.csv (pagina)",
         "qualificacao": "diferencas minimas ao nivel de URL, metricas agregadas praticamente identicas"},
        {"dominio": "URL", "conclusao": "DeepSeek como melhor compromisso Precision/Recall/F1",
         "full": "1o-3o lugares, F1 0.7672-0.7687", "unseen": "1o-3o lugares, F1 0.6829-0.6880",
         "classificacao": "ESTAVEL", "evidencia": "rankings_individuais.csv",
         "qualificacao": "posicao de topo preservada; F1 absoluto cai ~0.08"},
        {"dominio": "URL", "conclusao": "Gemini com Recall muito alto e menor seletividade",
         "full": "Recall 0.9845 (3 variantes), Precision 0.55-0.56",
         "unseen": "Recall=1.0 (3 variantes), Precision 0.42-0.43",
         "classificacao": "ESTAVEL", "evidencia": "url_full_vs_unseen.csv",
         "qualificacao": "padrao qualitativo preservado (Recall no teto, Precision baixa)"},
        {"dominio": "URL", "conclusao": "Vantagem de Precision/F1 do DeepSeek sobre Gemini (par decisivo)",
         "full": "McNemar p=3.59e-5 (signif.); bootstrap Precision e F1 excluem zero",
         "unseen": "McNemar p=1.52e-5 (signif.); bootstrap Precision e F1 excluem zero",
         "classificacao": "ESTAVEL", "evidencia": "inferencia_consolidada.csv linhas URL DeepSeek_Geral_x_Gemini_Ontologia",
         "qualificacao": "evidencia estatistica robusta mantida nos dois cenarios"},
        {"dominio": "URL", "conclusao": "DeepSeek x Gemma: McNemar estavel, mas magnitude do efeito de Recall/F1 cresce no UNSEEN",
         "full": "McNemar p=0.260 (n.s.); Precision IC inclui zero (n.c.); F1 IC=[-0.007;0.090] inclui zero (n.s.); Recall IC=[0.008;0.147] exclui zero (favor DeepSeek, unica metrica sustentada no FULL)",
         "unseen": "McNemar p=0.143 (n.s., permanece nao significativo); Precision IC ainda inclui zero (n.c.); Recall IC=[0.109;0.348] exclui zero e F1 IC=[0.030;0.205] passa a excluir zero (ambos favor DeepSeek)",
         "classificacao": "PARCIALMENTE INSTAVEL", "evidencia": "inferencia_consolidada.csv linhas URL DeepSeek_Geral_x_Gemma_Ontologia",
         "qualificacao": "McNemar (teste mais direto de discordancia pareada) permanece nao significativo em ambos os cenarios -- nao ha contradicao com o bootstrap, que mede propriedade distinta (secao 6.4/14.3); a mudanca no UNSEEN nao decorre de 'n menor' (que tenderia a alargar ICs) e sim do AUMENTO DE MAGNITUDE do efeito observado (deltaF1 full=+0.0415 -> unseen=+0.1141; deltaRecall full=+0.0775 -> unseen=+0.2174), associado a concentracao das discordancias em ACCEPT (10 a favor do DeepSeek, 0 a favor do Gemma no UNSEEN)"},
        {"dominio": "URL", "conclusao": "Mudanca de ranking intermediario Gemini x Gemma",
         "full": "familia Gemma (F1 medio) acima de Gemini",
         "unseen": "familia Gemini (F1 medio) acima de Gemma; Gemma Scholar individualmente ainda acima de Gemini Geral",
         "classificacao": "PARCIALMENTE INSTAVEL", "evidencia": "familias.csv (URL_FULL vs URL_UNSEEN194)",
         "qualificacao": "unica troca de posicao relativa de familia observada em toda a consolidacao; nao afeta o topo (DeepSeek) nem a base (Embedding/Ontologia)"},
        {"dominio": "URL", "conclusao": "Embeddings com Recall alto e Precision baixa",
         "full": "Recall 0.92-0.98, Precision 0.44-0.45", "unseen": "Recall 0.96-0.98, Precision 0.30-0.31",
         "classificacao": "ESTAVEL", "evidencia": "url_full_vs_unseen.csv",
         "qualificacao": "padrao qualitativo preservado, magnitude da Precision cai mais"},
        {"dominio": "URL", "conclusao": "Ontologia com Recall alto e seletividade muito baixa",
         "full": "Recall=0.9612, Precision=0.4247 (ja a mais baixa)", "unseen": "Recall=0.9565, Precision=0.2716 (a mais baixa entre as 13, ultimo lugar em F1)",
         "classificacao": "PARCIALMENTE INSTAVEL", "evidencia": "url_full_vs_unseen.csv linha onto",
         "qualificacao": "maior queda absoluta de F1 entre as 13 abordagens de URL (-0.166)"},
        {"dominio": "URL", "conclusao": "Estabilidade intrafamilia DeepSeek",
         "full": "nao auditado individualmente nesta consolidacao",
         "unseen": "Scholar x Geral=6; Scholar x Ontologia=6; Geral x Ontologia=6 (de 165 URLs tematicas)",
         "classificacao": "ESTAVEL COM QUALIFICACAO", "evidencia": "B_deepseek_divergencias_tematicas_unseen194_url.csv",
         "qualificacao": "proporcao de divergencia (~3.6%) maior que na pagina, mas metricas agregadas seguem muito proximas"},
    ]
    write_csv(TAB / "robustez_conclusoes.csv", robustez_rows,
              ["dominio", "conclusao", "full", "unseen", "classificacao", "evidencia", "qualificacao"])

    # =====================================================================
    # 7) EFICIENCIA (apenas FULL -- unseen nao teve tempo/custo persistido
    #    em nenhuma rodada anterior; registrado explicitamente como ausente)
    # =====================================================================
    eficiencia_rows = []
    for aid in APPROACH_ORDER:
        pt = pag_full_time[aid]
        ut = url_full_metrics[aid]
        eficiencia_rows.append({
            "abordagem": aid, "familia": FAMILY_MAP[aid],
            "pagina_possui_chamadas_api": pt["possui_chamadas_api"],
            "pagina_tempo_medio_completadas_ms": pt["tempo_medio_completadas_ms"],
            "pagina_tempo_total_tentativas_ms": pt["tempo_total_tentativas_ms"],
            "pagina_custo_total": pt["custo_total"],
            "url_tempo_medio_ms": ut["time_mean_ms"],
            "url_tempo_total_ms": ut["time_total_ms"],
            "url_tempo_p95_ms": ut["time_p95_ms"],
            "unseen194_tempo_persistido": "NAO -- tempo/custo nao foram recalculados nem persistidos nas Rodadas 2/3/5/6 (fora do escopo aprovado)",
        })
    write_csv(TAB / "eficiencia.csv", eficiencia_rows, list(eficiencia_rows[0].keys()))

    # =====================================================================
    # JSON consolidado
    # =====================================================================
    unseen_audit = json.loads(UNSEEN_194_AUDIT_SUMMARY.read_text(encoding="utf-8"))

    master = {
        "titulo": "Consolidacao Experimental Mestre -- Focused Crawler TEA (Dissertacao PGCC/UEFS)",
        "abordagens_13": {aid: {"label": LABEL_MAP[aid], "familia": FAMILY_MAP[aid]} for aid in APPROACH_ORDER},
        "modelos": {
            "gemini": "models/gemini-3.1-flash-lite",
            "deepseek": "deepseek-v4-flash",
            "ollama": "gemma2:2b",
        },
        "thresholds_congelados": {
            "url_ontologia": 0.24, "url_embedding": 0.18,
            "pagina_ontologia": 0.24, "pagina_embedding": 0.54,
        },
        "universos": {
            "pool_completo": {"total": 408, "ACCEPT": 129, "REJECT": 180, "PENDENTE": 99, "tematico": 309},
            "piloto_calibracao": {
                "arquivo_canonico": r"<WORKSPACE>\calibracao_piloto_multilingue.xlsx",
                "total": 194, "unicas": 194, "ACCEPT": 71, "REJECT": 95, "PENDENTE": 28,
                "pilot_gold_csv": {"total": 166, "ACCEPT": 71, "REJECT": 95, "nota": "subconjunto exato ACCEPT/REJECT das 194, efetivamente usado no sweep de thresholds"},
            },
            "unseen_194": {
                "definicao": "pool408 cujo canonical NAO esta entre as 194 URLs canonicas do piloto (definicao conservadora, inclui PENDENTE do piloto como 'visto')",
                "intersecao_piloto_pool": unseen_audit["overlap_piloto194_x_pool408"]["interseccao_canonica"],
                "piloto_fora_do_pool": unseen_audit["overlap_piloto194_x_pool408"]["piloto_nao_no_pool"],
                "piloto_fora_do_pool_labels": "5 URLs, todas REJECT (IFSUL x3, gov.br imposto de renda x2)",
                "total": 219, "ACCEPT": 46, "REJECT": 119, "PENDENTE": 54, "tematico": 165,
                "prevalencia_ACCEPT_pct": 27.88,
            },
            "unseen_166_alternativo_nao_adotado": {
                "definicao": "pool408 - URLs de pilot_gold.csv", "total": 247,
                "nota": "auditado na Rodada 0 apenas para comparacao metodologica; NAO usado nos resultados oficiais desta consolidacao",
            },
            "prevalencia_ACCEPT_full_pct": round(129 / 309 * 100, 1),
            "prevalencia_ACCEPT_unseen_pct": round(46 / 165 * 100, 1),
        },
        "qc_issues": qc_issues,
        "ranking_url_unseen194_confere_com_correcao_aprovada": ranking_url_unseen_confere,
        "arquivos_tabelas": sorted(p.name for p in TAB.glob("*.csv")),
    }

    with open(HERE / "consolidacao_experimental_mestre.json", "w", encoding="utf-8") as f:
        json.dump(master, f, ensure_ascii=False, indent=2)

    print("QC issues:", qc_issues if qc_issues else "NENHUMA")
    print("Ranking URL_UNSEEN194 confere com correcao aprovada:", ranking_url_unseen_confere)
    print("Arquivos gerados em", TAB)
    for p in sorted(TAB.glob("*.csv")):
        print(" -", p.name)


if __name__ == "__main__":
    main()
