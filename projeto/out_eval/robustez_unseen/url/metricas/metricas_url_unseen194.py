#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Rodada 5 — metricas de URL/pre-download no UNSEEN_194.

Reaplica EXATAMENTE as mesmas regras de
out_eval/pool_url_metrics_r1/compute_metrics_r1.py, restringindo o
universo as 219 URLs do UNSEEN_194 (Rodada 0, congelado) e cruzando com as
predicoes ja persistidas (Rodada 4, aprovado). Nenhum modelo/API e
reexecutado; nenhum threshold e alterado; nenhuma recalibracao e feita.

Somente leitura em relacao a:
  - out_eval/gold_humano/gold_final_pool_408.csv
  - experimento_04_pool_url/manifest.json
  - experimento_04_pool_url/<approach_id>/decisions_pool_url.csv
  - out_eval/robustez_unseen/auditoria/unseen_194.csv
  - out_eval/pool_url_metrics_r1/metrics_r1_full.csv  (resultados FULL ja persistidos)

Gera artefatos exclusivamente em:
  out_eval/robustez_unseen/url/metricas/
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # <PROJECT_ROOT>

GOLD_PATH = ROOT / "out_eval" / "gold_humano" / "gold_final_pool_408.csv"
EXP_DIR = ROOT / "experimento_04_pool_url"
MANIFEST_PATH = EXP_DIR / "manifest.json"
UNSEEN_194_PATH = ROOT / "out_eval" / "robustez_unseen" / "auditoria" / "unseen_194.csv"
FULL_METRICS_PATH = ROOT / "out_eval" / "pool_url_metrics_r1" / "metrics_r1_full.csv"

OUT_METRICS = HERE / "metricas_url_unseen194.csv"
OUT_COMPARE = HERE / "full_vs_unseen194_url.csv"
OUT_RANKING = HERE / "ranking_full_vs_unseen194_url.csv"
OUT_FAMILIA = HERE / "ranking_familias_url.csv"
OUT_SUMMARY = HERE / "metricas_url_unseen194_summary.json"

N_TOTAL_POOL = 408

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


def load_gold():
    with GOLD_PATH.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    gold = {r["url"].strip(): r["gold_final"].strip().upper() for r in rows}
    assert len(gold) == N_TOTAL_POOL
    return gold


def load_manifest():
    m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    approaches = m["approaches"]
    assert len(approaches) == 13
    return approaches


def load_decisions(approach_id):
    csv_path = EXP_DIR / approach_id / "decisions_pool_url.csv"
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == N_TOTAL_POOL
    return {r["url"].strip(): r for r in rows}


def load_unseen_194_urls():
    with open(UNSEEN_194_PATH, encoding="utf-8") as f:
        return [r["url"].strip() for r in csv.DictReader(f)]


def load_full_metrics():
    with open(FULL_METRICS_PATH, encoding="utf-8") as f:
        return {r["approach_id"]: r for r in csv.DictReader(f)}


def safe_div(a, b):
    return (a / b) if b else None


def mcc(tp, fp, fn, tn):
    num = (tp * tn) - (fp * fn)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (num / den) if den else None


def fmt(x, nd=4):
    if x is None:
        return ""
    if isinstance(x, float):
        return round(x, nd)
    return x


def main():
    gold = load_gold()
    approaches = load_manifest()
    unseen_urls = load_unseen_194_urls()
    unseen_set = set(unseen_urls)
    assert len(unseen_set) == 219

    thematic_unseen = {u for u in unseen_set if gold[u] in ("ACCEPT", "REJECT")}
    assert len(thematic_unseen) == 165

    n_accept_unseen = sum(1 for u in thematic_unseen if gold[u] == "ACCEPT")
    n_reject_unseen = sum(1 for u in thematic_unseen if gold[u] == "REJECT")
    prevalencia_accept_unseen = n_accept_unseen / len(thematic_unseen)

    full_metrics = load_full_metrics()
    prevalencia_accept_full = 129 / 309  # ja documentado nas rodadas anteriores

    metrics_rows = []
    compare_rows = []

    for aid in approaches:
        decisions = load_decisions(aid)

        tp = fp = fn = tn = 0
        for u in thematic_unseen:
            g = gold[u]
            p = decisions[u]["decision"]
            if p not in ("ACCEPT", "REJECT"):
                continue  # nao deve ocorrer (Rodada 4: 165/165 em todas)
            if g == "ACCEPT" and p == "ACCEPT":
                tp += 1
            elif g == "REJECT" and p == "ACCEPT":
                fp += 1
            elif g == "ACCEPT" and p == "REJECT":
                fn += 1
            elif g == "REJECT" and p == "REJECT":
                tn += 1

        n_metricas = tp + fp + fn + tn
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = (safe_div(2 * precision * recall, precision + recall)
              if precision is not None and recall is not None and (precision + recall) > 0
              else None)
        accuracy = safe_div(tp + tn, n_metricas)
        specificity = safe_div(tn, tn + fp)
        balanced_accuracy = ((recall + specificity) / 2
                              if recall is not None and specificity is not None else None)
        mcc_val = mcc(tp, fp, fn, tn)

        metrics_rows.append({
            "approach_id": aid,
            "familia": FAMILY_MAP[aid],
            "N_metricas": n_metricas,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "Precision": fmt(precision), "Recall": fmt(recall), "F1": fmt(f1),
            "Accuracy": fmt(accuracy), "Specificity": fmt(specificity),
            "BalancedAccuracy": fmt(balanced_accuracy), "MCC": fmt(mcc_val),
        })

        fr = full_metrics[aid]
        full_p = float(fr["precision"]) if fr["precision"] not in ("", None) else None
        full_r = float(fr["recall"]) if fr["recall"] not in ("", None) else None
        full_f1 = float(fr["f1"]) if fr["f1"] not in ("", None) else None

        def delta(u, f):
            return round(u - f, 4) if (u is not None and f is not None) else None

        compare_rows.append({
            "approach_id": aid,
            "familia": FAMILY_MAP[aid],
            "N_full": fr["n_tematico"],
            "N_unseen": n_metricas,
            "Precision_full": fmt(full_p), "Precision_unseen": fmt(precision),
            "Precision_delta_unseen_menos_full": delta(precision, full_p),
            "Recall_full": fmt(full_r), "Recall_unseen": fmt(recall),
            "Recall_delta_unseen_menos_full": delta(recall, full_r),
            "F1_full": fmt(full_f1), "F1_unseen": fmt(f1),
            "F1_delta_unseen_menos_full": delta(f1, full_f1),
        })

    with open(OUT_METRICS, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics_rows[0].keys()))
        w.writeheader()
        for r in metrics_rows:
            w.writerow(r)

    with open(OUT_COMPARE, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(compare_rows[0].keys()))
        w.writeheader()
        for r in compare_rows:
            w.writerow(r)

    # ---------------------------------------------------------------
    # Ranking FULL e UNSEEN por F1 + posicao por familia
    # ---------------------------------------------------------------
    def ffloat(v):
        return float(v) if v not in ("", None) else None

    rank_src = [{"approach_id": r["approach_id"], "familia": r["familia"],
                 "F1_full": ffloat(r["F1_full"]), "F1_unseen": ffloat(r["F1_unseen"])}
                for r in compare_rows]

    ranking_full = sorted(rank_src, key=lambda x: (x["F1_full"] is None, -(x["F1_full"] or -1)))
    ranking_unseen = sorted(rank_src, key=lambda x: (x["F1_unseen"] is None, -(x["F1_unseen"] or -1)))
    pos_full = {r["approach_id"]: i + 1 for i, r in enumerate(ranking_full)}
    pos_unseen = {r["approach_id"]: i + 1 for i, r in enumerate(ranking_unseen)}

    with open(OUT_RANKING, "w", newline="", encoding="utf-8-sig") as f:
        fieldnames = ["approach_id", "familia", "F1_full", "posicao_full",
                      "F1_unseen", "posicao_unseen", "delta_posicao_unseen_menos_full"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rank_src:
            ap = r["approach_id"]
            w.writerow({
                "approach_id": ap, "familia": r["familia"],
                "F1_full": r["F1_full"], "posicao_full": pos_full[ap],
                "F1_unseen": r["F1_unseen"], "posicao_unseen": pos_unseen[ap],
                "delta_posicao_unseen_menos_full": pos_unseen[ap] - pos_full[ap],
            })

    from collections import defaultdict
    fam_full = defaultdict(list)
    fam_unseen = defaultdict(list)
    for r in rank_src:
        fam_full[r["familia"]].append(r["F1_full"])
        fam_unseen[r["familia"]].append(r["F1_unseen"])
    fam_summary = []
    for fam in sorted(fam_full):
        f_full = [v for v in fam_full[fam] if v is not None]
        f_unseen = [v for v in fam_unseen[fam] if v is not None]
        fam_summary.append({
            "familia": fam,
            "F1_medio_full": round(sum(f_full) / len(f_full), 4) if f_full else None,
            "F1_medio_unseen": round(sum(f_unseen) / len(f_unseen), 4) if f_unseen else None,
        })
    fam_summary_full_sorted = sorted(fam_summary, key=lambda x: -(x["F1_medio_full"] or -1))
    fam_summary_unseen_sorted = sorted(fam_summary, key=lambda x: -(x["F1_medio_unseen"] or -1))

    with open(OUT_FAMILIA, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["familia", "F1_medio_full", "F1_medio_unseen"])
        w.writeheader()
        for r in fam_summary:
            w.writerow(r)

    summary = {
        "regras_metodologicas": "Replica exata da logica de out_eval/pool_url_metrics_r1/compute_metrics_r1.py, restrita ao universo UNSEEN_194 (219 URLs, 165 tematicas). Nenhum threshold/regra alterado. Nenhum modelo/API reexecutado.",
        "N_metricas_confirmado_165_em_todas": all(r["N_metricas"] == 165 for r in metrics_rows),
        "composicao_prevalencia": {
            "full_tematico_total": 309,
            "full_ACCEPT": 129,
            "full_prevalencia_ACCEPT_pct": round(prevalencia_accept_full * 100, 1),
            "unseen_tematico_total": len(thematic_unseen),
            "unseen_ACCEPT": n_accept_unseen,
            "unseen_REJECT": n_reject_unseen,
            "unseen_prevalencia_ACCEPT_pct": round(prevalencia_accept_unseen * 100, 1),
            "nota": "registrada apenas como diferenca de composicao entre full e unseen; nao atribuida automaticamente a nenhuma metrica especifica nesta rodada",
        },
        "ranking_full_por_F1": [r["approach_id"] for r in ranking_full],
        "ranking_unseen_por_F1": [r["approach_id"] for r in ranking_unseen],
        "familias_ordenadas_por_F1_medio_full": [r["familia"] for r in fam_summary_full_sorted],
        "familias_ordenadas_por_F1_medio_unseen": [r["familia"] for r in fam_summary_unseen_sorted],
        "arquivos_gerados": {
            "metricas_unseen": str(OUT_METRICS),
            "full_vs_unseen": str(OUT_COMPARE),
            "ranking": str(OUT_RANKING),
            "ranking_familias": str(OUT_FAMILIA),
        },
    }

    with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print()
    print("=== Metricas UNSEEN_194 (URL) por abordagem ===")
    for r in metrics_rows:
        print(f"  {r['approach_id']:50s} N={r['N_metricas']:3d} "
              f"TP={r['TP']:3d} FP={r['FP']:3d} FN={r['FN']:2d} TN={r['TN']:3d} "
              f"P={r['Precision']} R={r['Recall']} F1={r['F1']}")
    print()
    print("=== FULL x UNSEEN (URL, deltas = unseen - full) ===")
    for r in compare_rows:
        print(f"  {r['approach_id']:50s} "
              f"P: {r['Precision_full']} -> {r['Precision_unseen']} (d={r['Precision_delta_unseen_menos_full']})  "
              f"R: {r['Recall_full']} -> {r['Recall_unseen']} (d={r['Recall_delta_unseen_menos_full']})  "
              f"F1: {r['F1_full']} -> {r['F1_unseen']} (d={r['F1_delta_unseen_menos_full']})")


if __name__ == "__main__":
    main()
