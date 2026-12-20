#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Rodada 2 — metricas de PAGINA no UNSEEN_194.

Reaplica EXATAMENTE as mesmas regras de
out_eval/metricas_conteudo_408/run_metrics_conteudo.py (compute_confusion /
thematic_metrics), restringindo o universo as 219 URLs do UNSEEN_194
(Rodada 0, aprovado) e cruzando com as predicoes ja persistidas (Rodada 1,
aprovado). Nenhum modelo/API e reexecutado; nenhum threshold e alterado.

Somente leitura em relacao a:
  - out_eval/gold_humano/gold_final_pool_408.csv
  - experimento_04_pool_content_snapshot_sem_min_chars/{snapshot_index.jsonl,manifest.json,*/pool_decisions_*.csv}
  - out_eval/robustez_unseen/auditoria/unseen_194.csv
  - out_eval/metricas_conteudo_408/thematic_metrics.csv  (resultados FULL ja persistidos)

Gera artefatos exclusivamente em:
  out_eval/robustez_unseen/pagina/metricas/
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]  # <PROJECT_ROOT>

GOLD_PATH = ROOT / "out_eval" / "gold_humano" / "gold_final_pool_408.csv"
SNAPSHOT_DIR = ROOT / "experimento_04_pool_content_snapshot_sem_min_chars"
SNAPSHOT_INDEX = SNAPSHOT_DIR / "snapshot_index.jsonl"
MANIFEST_PATH = SNAPSHOT_DIR / "manifest.json"
UNSEEN_194_PATH = ROOT / "out_eval" / "robustez_unseen" / "auditoria" / "unseen_194.csv"
FULL_THEMATIC_PATH = ROOT / "out_eval" / "metricas_conteudo_408" / "thematic_metrics.csv"

OUT_DECOMP = HERE / "decomposicao_universos_unseen194.csv"
OUT_METRICS = HERE / "metricas_pagina_unseen194.csv"
OUT_COMPARE = HERE / "full_vs_unseen194.csv"
OUT_SUMMARY = HERE / "metricas_pagina_unseen194_summary.json"

N_TOTAL_POOL = 408


# ---------------------------------------------------------------------------
# Carregamento (identico em espirito ao script da avaliacao principal)
# ---------------------------------------------------------------------------

def load_gold():
    gold = {}
    with open(GOLD_PATH, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            gold[r["url"]] = r["gold_final"]
    if len(gold) != N_TOTAL_POOL:
        raise SystemExit(f"ERRO: gold com {len(gold)} URLs, esperado {N_TOTAL_POOL}")
    return gold


def load_snapshot_index():
    snap = {}
    with open(SNAPSHOT_INDEX, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            snap[d["url"]] = d
    if len(snap) != N_TOTAL_POOL:
        raise SystemExit(f"ERRO: snapshot_index com {len(snap)} URLs, esperado {N_TOTAL_POOL}")
    return snap


def load_manifest():
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        m = json.load(f)
    return m["approaches"]


def load_decisions(csv_path_str):
    full_path = ROOT / csv_path_str.replace("\\", "/")
    with open(full_path, newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != N_TOTAL_POOL:
        raise SystemExit(f"ERRO: {full_path} tem {len(rows)} linhas, esperado {N_TOTAL_POOL}")
    return {r["url"]: r for r in rows}


def load_unseen_194_urls():
    with open(UNSEEN_194_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r["url"] for r in rows]


def load_full_thematic():
    with open(FULL_THEMATIC_PATH, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return {r["abordagem"]: r for r in rows}


# ---------------------------------------------------------------------------
# Confusao / metricas — REPLICA EXATA da logica de run_metrics_conteudo.py,
# restrita a um universo de URLs (gold_subset ja filtrado ao UNSEEN_194).
# ---------------------------------------------------------------------------

def compute_confusion(decisions, gold_subset):
    TP = TN = FP = FN = 0
    n_gold_pendente_pred_valid = 0
    n_gold_valid_pred_pendente = 0
    n_both_pendente = 0

    for url, g in gold_subset.items():
        row = decisions.get(url)
        pred = row["decision"] if row and row["decision"] in ("ACCEPT", "REJECT") else None

        if g == "PENDENTE" and pred is not None:
            n_gold_pendente_pred_valid += 1
            continue
        if g in ("ACCEPT", "REJECT") and pred is None:
            n_gold_valid_pred_pendente += 1
            continue
        if g == "PENDENTE" and pred is None:
            n_both_pendente += 1
            continue

        if pred == "ACCEPT" and g == "ACCEPT":
            TP += 1
        elif pred == "ACCEPT" and g == "REJECT":
            FP += 1
        elif pred == "REJECT" and g == "ACCEPT":
            FN += 1
        elif pred == "REJECT" and g == "REJECT":
            TN += 1

    return {
        "TP": TP, "TN": TN, "FP": FP, "FN": FN,
        "n_gold_pendente_pred_valid_excluded": n_gold_pendente_pred_valid,
        "n_gold_valid_pred_pendente_excluded": n_gold_valid_pred_pendente,
        "n_both_pendente_excluded": n_both_pendente,
    }


def thematic_metrics(conf):
    TP, TN, FP, FN = conf["TP"], conf["TN"], conf["FP"], conf["FN"]
    n = TP + TN + FP + FN

    precision = TP / (TP + FP) if (TP + FP) > 0 else None
    recall = TP / (TP + FN) if (TP + FN) > 0 else None
    specificity = TN / (TN + FP) if (TN + FP) > 0 else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and (precision + recall) > 0
          else None)
    accuracy = (TP + TN) / n if n > 0 else None
    bal_acc = ((recall + specificity) / 2
               if recall is not None and specificity is not None else None)

    mcc_denom = math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)) if n > 0 else 0
    mcc = ((TP * TN - FP * FN) / mcc_denom) if mcc_denom > 0 else None

    return {
        "n_eligible": n,
        "Precision": precision, "Recall": recall, "Specificity": specificity,
        "F1": f1, "Accuracy": accuracy, "BalancedAccuracy": bal_acc, "MCC": mcc,
    }


def fmt(x, nd=4):
    if x is None:
        return ""
    if isinstance(x, float):
        return round(x, nd)
    return x


def main():
    gold = load_gold()
    snap = load_snapshot_index()
    approaches = load_manifest()
    unseen_urls = load_unseen_194_urls()
    full_thematic = load_full_thematic()

    unseen_set = set(unseen_urls)
    if len(unseen_set) != 219:
        raise SystemExit(f"ERRO: unseen_194 com {len(unseen_set)} URLs, esperado 219")

    gold_unseen = {u: gold[u] for u in unseen_set}

    # -----------------------------------------------------------------
    # 1) Decomposicao das 36 URLs processable=false do UNSEEN_194 por gold
    # -----------------------------------------------------------------
    npf_unseen = [u for u in unseen_set if not snap[u]["processable"]]
    npf_dist = {"ACCEPT": 0, "REJECT": 0, "PENDENTE": 0}
    for u in npf_unseen:
        npf_dist[gold[u]] += 1

    n_pf_total = len(npf_unseen)
    if n_pf_total != 36:
        raise SystemExit(f"ERRO: processable=false no unseen194 = {n_pf_total}, esperado 36")

    decomp_rows = []
    decomp_rows.append({
        "grupo": "UNSEEN194_processable_false (baseline, antes de qualquer classificador)",
        "n": n_pf_total,
        "gold_ACCEPT": npf_dist["ACCEPT"],
        "gold_REJECT": npf_dist["REJECT"],
        "gold_PENDENTE": npf_dist["PENDENTE"],
    })

    # -----------------------------------------------------------------
    # 2-5) Por abordagem: decompor PENDENTE de predicao e universo da matriz
    # -----------------------------------------------------------------
    metrics_rows = []
    compare_rows = []

    for name, info in approaches.items():
        decisions = load_decisions(info["decisions_csv"])

        # PENDENTE-baseline (processable=false) e PENDENTE-classificador (processable=true)
        pend_baseline_gold = {"ACCEPT": 0, "REJECT": 0, "PENDENTE": 0}
        pend_classifier_gold = {"ACCEPT": 0, "REJECT": 0, "PENDENTE": 0}
        n_pend_baseline = 0
        n_pend_classifier = 0

        for u in unseen_set:
            row = decisions.get(u)
            dec = row["decision"] if row else ""
            if dec in ("ACCEPT", "REJECT"):
                continue
            processable = snap[u]["processable"]
            g = gold[u]
            if processable:
                n_pend_classifier += 1
                pend_classifier_gold[g] += 1
            else:
                n_pend_baseline += 1
                pend_baseline_gold[g] += 1

        decomp_rows.append({
            "grupo": f"{name} :: PENDENTE-baseline (processable=false)",
            "n": n_pend_baseline,
            "gold_ACCEPT": pend_baseline_gold["ACCEPT"],
            "gold_REJECT": pend_baseline_gold["REJECT"],
            "gold_PENDENTE": pend_baseline_gold["PENDENTE"],
        })
        decomp_rows.append({
            "grupo": f"{name} :: PENDENTE-classificador (processable=true)",
            "n": n_pend_classifier,
            "gold_ACCEPT": pend_classifier_gold["ACCEPT"],
            "gold_REJECT": pend_classifier_gold["REJECT"],
            "gold_PENDENTE": pend_classifier_gold["PENDENTE"],
        })

        # matriz tematica restrita ao UNSEEN_194
        conf = compute_confusion(decisions, gold_unseen)
        tm = thematic_metrics(conf)

        n_gold_tematico = sum(1 for g in gold_unseen.values() if g in ("ACCEPT", "REJECT"))  # 165
        excl_baseline_tematico = pend_baseline_gold["ACCEPT"] + pend_baseline_gold["REJECT"]
        excl_classifier_tematico = pend_classifier_gold["ACCEPT"] + pend_classifier_gold["REJECT"]

        metrics_rows.append({
            "abordagem": name,
            "N_total_unseen": len(unseen_set),
            "N_gold_tematico_unseen": n_gold_tematico,
            "N_metricas_efetivo": tm["n_eligible"],
            "excluido_gold_tematico_por_PENDENTE_baseline": excl_baseline_tematico,
            "excluido_gold_tematico_por_PENDENTE_classificador": excl_classifier_tematico,
            "gold_PENDENTE_excluido_pred_valido": conf["n_gold_pendente_pred_valid_excluded"],
            "ambos_PENDENTE_excluido": conf["n_both_pendente_excluded"],
            "TP": conf["TP"], "TN": conf["TN"], "FP": conf["FP"], "FN": conf["FN"],
            "Precision": fmt(tm["Precision"]),
            "Recall": fmt(tm["Recall"]),
            "F1": fmt(tm["F1"]),
            "Accuracy": fmt(tm["Accuracy"]),
            "Specificity": fmt(tm["Specificity"]),
            "BalancedAccuracy": fmt(tm["BalancedAccuracy"]),
            "MCC": fmt(tm["MCC"]),
        })

        # ---------------------------------------------------------
        # FULL x UNSEEN (recupera FULL ja persistido, sem recalcular)
        # ---------------------------------------------------------
        full_row = full_thematic.get(name)
        if full_row is None:
            raise SystemExit(f"ERRO: abordagem {name} nao encontrada em thematic_metrics.csv (FULL)")

        def pf(v):
            return float(v) if v not in ("", None) else None

        full_p, full_r, full_f1 = pf(full_row["Precision"]), pf(full_row["Recall"]), pf(full_row["F1"])
        uns_p, uns_r, uns_f1 = tm["Precision"], tm["Recall"], tm["F1"]

        def delta(u, f):
            return round(u - f, 4) if (u is not None and f is not None) else None

        compare_rows.append({
            "abordagem": name,
            "N_metricas_full": full_row["n_eligible"],
            "N_metricas_unseen": tm["n_eligible"],
            "Precision_full": fmt(full_p),
            "Precision_unseen": fmt(uns_p),
            "Precision_delta_unseen_menos_full": delta(uns_p, full_p),
            "Recall_full": fmt(full_r),
            "Recall_unseen": fmt(uns_r),
            "Recall_delta_unseen_menos_full": delta(uns_r, full_r),
            "F1_full": fmt(full_f1),
            "F1_unseen": fmt(uns_f1),
            "F1_delta_unseen_menos_full": delta(uns_f1, full_f1),
        })

    # -----------------------------------------------------------------
    # grava arquivos
    # -----------------------------------------------------------------
    with open(OUT_DECOMP, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["grupo", "n", "gold_ACCEPT", "gold_REJECT", "gold_PENDENTE"])
        w.writeheader()
        for r in decomp_rows:
            w.writerow(r)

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

    summary = {
        "regras_metodologicas": "Replica exata de compute_confusion/thematic_metrics de out_eval/metricas_conteudo_408/run_metrics_conteudo.py, restrita ao universo UNSEEN_194 (219 URLs). Nenhum threshold/regra alterado. Nenhum modelo/API reexecutado.",
        "unseen194_processable_false_36": {
            "n": n_pf_total,
            "gold_ACCEPT": npf_dist["ACCEPT"],
            "gold_REJECT": npf_dist["REJECT"],
            "gold_PENDENTE": npf_dist["PENDENTE"],
        },
        "N_gold_tematico_unseen194": 165,
        "advertencia": "N_metricas efetivo por abordagem NAO e necessariamente 165 — depende de quantas dessas 165 URLs tiveram decisao vazia (PENDENTE-classificador). Ver metricas_pagina_unseen194.csv, coluna N_metricas_efetivo.",
        "arquivos_gerados": {
            "decomposicao": str(OUT_DECOMP),
            "metricas": str(OUT_METRICS),
            "full_vs_unseen": str(OUT_COMPARE),
        },
    }

    with open(OUT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print()
    print("=== Metricas UNSEEN_194 por abordagem ===")
    for r in metrics_rows:
        print(f"  {r['abordagem']:50s} N_metr={r['N_metricas_efetivo']:3d} "
              f"TP={r['TP']:2d} FP={r['FP']:2d} FN={r['FN']:2d} TN={r['TN']:2d} "
              f"P={r['Precision']} R={r['Recall']} F1={r['F1']} "
              f"excl_baseline={r['excluido_gold_tematico_por_PENDENTE_baseline']} "
              f"excl_clf={r['excluido_gold_tematico_por_PENDENTE_classificador']}")
    print()
    print("=== FULL x UNSEEN (deltas = unseen - full) ===")
    for r in compare_rows:
        print(f"  {r['abordagem']:50s} "
              f"P: {r['Precision_full']} -> {r['Precision_unseen']} (d={r['Precision_delta_unseen_menos_full']})  "
              f"R: {r['Recall_full']} -> {r['Recall_unseen']} (d={r['Recall_delta_unseen_menos_full']})  "
              f"F1: {r['F1_full']} -> {r['F1_unseen']} (d={r['F1_delta_unseen_menos_full']})")


if __name__ == "__main__":
    main()
