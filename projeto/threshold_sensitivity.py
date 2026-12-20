#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Análise de sensibilidade de limiar — Ontologia e Embedding.

Varre o limiar de decisão sobre os scores contínuos JÁ REGISTRADOS (não
re-executa o crawl) e calcula Precision/Recall/F1/Accuracy/matriz de confusão
vs gold a cada valor, identificando o ponto de operação que maximiza F1 (e
alternativas favoráveis a recall/precisão). Justifica os limiares com dado
(curva P/R/F1) em vez de um número fixo escolhido à mão.

Só se aplica a abordagens com score contínuo (ontologia, embedding). O LLM é
binário e não tem limiar.

Uso:
  python threshold_sensitivity.py \
    --onto-decisions experimento_04/onto/decisions_*.csv \
    --emb-decisions  experimento_04/emb_representativo_google_scholar/decisions_*.csv \
    --relevance-judgments out_eval/gold.csv \
    --level pre --output out_eval/threshold

  --level pre   → varre o limiar da URL   (coluna pre_score)
  --level post  → varre o limiar da página (coluna post_score — representação
                  textual ÚNICA por página, sem chunks/MAX; decisão de
                  2026-07-10, ver NOTA_METODOLOGICA.md)
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
from typing import List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from focused_crawler import metrics

# Versão da arquitetura de classificação de conteúdo à qual esta calibração se
# refere — registrada em cada sensitivity_summary_*.json para não confundir
# com calibrações anteriores feitas sob arquiteturas diferentes (ex.: a versão
# anterior com segmentação em blocos + agregação MAX, descontinuada em
# 2026-07-10). Atualize esta string se o mecanismo de pós-classificação mudar
# de novo.
ARCHITECTURE_VERSION = "no-chunks-single-text-2026-07-10"


def _expand(path: Optional[str]) -> Optional[str]:
    """Resolve curinga (glob) para o CSV mais recente, se houver."""
    if not path:
        return None
    hits = sorted(glob.glob(path), key=os.path.getmtime)
    return hits[-1] if hits else path


def _scored(rows: List[dict], level: str) -> List[Tuple[str, float]]:
    """Extrai (url, score) das linhas processadas no nível pedido."""
    if level == "pre":
        return [(r["url"], r["pre_score"]) for r in rows
                if r["pre_status"] == "COMPLETED"]
    return [(r["url"], r["post_score"]) for r in rows
            if r["post_status"] == "COMPLETED"]


def main() -> None:
    p = argparse.ArgumentParser(description="Sensibilidade de limiar (onto/emb) vs gold.")
    p.add_argument("--onto-decisions", help="CSV de decisões da Ontologia.")
    p.add_argument("--emb-decisions", help="CSV de decisões do Embedding.")
    p.add_argument("--relevance-judgments", required=True, help="CSV do gold standard.")
    p.add_argument("--level", choices=["pre", "post"], default="pre",
                   help="Nível do score a varrer (default: pre).")
    p.add_argument("--min", type=float, default=0.0)
    p.add_argument("--max", type=float, default=1.0)
    p.add_argument("--step", type=float, default=0.02)
    p.add_argument("--output", default="out_eval/threshold")
    p.add_argument("--min-precision-for-recall-pick", type=float, default=0.5,
                   help="Precisão mínima exigida ao escolher a alternativa "
                        "favorável a recall (default: 0.5).")
    p.add_argument("--min-recall-for-precision-pick", type=float, default=0.5,
                   help="Recall mínimo exigido ao escolher a alternativa "
                        "favorável a precisão (default: 0.5).")
    a = p.parse_args()

    gold = _load_gold(a.relevance_judgments)
    os.makedirs(a.output, exist_ok=True)
    thresholds = metrics.frange(a.min, a.max, a.step)

    approaches = {
        "onto": _expand(a.onto_decisions),
        "embedding": _expand(a.emb_decisions),
    }
    summary = {
        "architecture_version": ARCHITECTURE_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "level": a.level,
        "relevance_judgments": os.path.abspath(a.relevance_judgments),
        "grid": {"min": a.min, "max": a.max, "step": a.step},
        "n_gold_labeled": sum(1 for v in gold.values() if v in ("ACCEPT", "REJECT")),
        "approaches": {},
    }
    for name, path in approaches.items():
        if not path or not os.path.exists(path):
            continue
        rows = metrics.load_rows(path)
        scored = _scored(rows, a.level)
        sweep = metrics.threshold_sweep(scored, gold, thresholds)
        best_f1 = metrics.best_threshold(sweep)
        best_recall = metrics.best_by_recall(sweep, a.min_precision_for_recall_pick)
        best_precision = metrics.best_by_precision(sweep, a.min_recall_for_precision_pick)

        # curva completa em CSV, com matriz de confusão por limiar
        curve_path = os.path.join(a.output, f"sweep_{name}_{a.level}.csv")
        with open(curve_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["threshold", "precision", "recall",
                                              "f1", "accuracy", "n_accept", "n_eval",
                                              "tp", "fp", "fn", "tn"])
            w.writeheader()
            w.writerows(sweep)

        summary["approaches"][name] = {
            "decisions_csv": os.path.abspath(path),
            "n_eval": sweep[0]["n_eval"] if sweep else 0,
            "best_f1": best_f1,
            "best_recall_min_precision": {
                "min_precision_required": a.min_precision_for_recall_pick,
                **(best_recall or {}),
            },
            "best_precision_min_recall": {
                "min_recall_required": a.min_recall_for_precision_pick,
                **(best_precision or {}),
            },
        }
        n_eval = summary["approaches"][name]["n_eval"]
        if best_f1:
            print(f"[SENS] {name:9s} ({a.level}) melhor F1 em threshold={best_f1['threshold']}: "
                  f"P={best_f1['precision']:.3f} R={best_f1['recall']:.3f} F1={best_f1['f1']:.3f} "
                  f"(tp={best_f1['tp']} fp={best_f1['fp']} fn={best_f1['fn']} tn={best_f1['tn']} n={n_eval})")
        if best_recall:
            print(f"[SENS] {name:9s} ({a.level}) melhor RECALL (P>={a.min_precision_for_recall_pick}) "
                  f"em threshold={best_recall['threshold']}: "
                  f"P={best_recall['precision']:.3f} R={best_recall['recall']:.3f} F1={best_recall['f1']:.3f}")
        if best_precision:
            print(f"[SENS] {name:9s} ({a.level}) melhor PRECISION (R>={a.min_recall_for_precision_pick}) "
                  f"em threshold={best_precision['threshold']}: "
                  f"P={best_precision['precision']:.3f} R={best_precision['recall']:.3f} F1={best_precision['f1']:.3f}")
        print(f"[SENS] curva salva: {curve_path}")

    summary_path = os.path.join(a.output, f"sensitivity_summary_{a.level}.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[SENS] resumo salvo: {summary_path}")


def _load_gold(path: str) -> dict:
    """Lê o gold (final_label, pula PENDING; ou formato legado)."""
    gold: dict = {}
    for enc in ("utf-8", "latin-1"):
        try:
            with open(path, newline="", encoding=enc, errors="replace") as f:
                reader = csv.DictReader(f)
                fields = reader.fieldnames or []
                url_field = next((c for c in fields if "url" in c.lower()), None)
                label_field = ("final_label" if "final_label" in fields
                               else next((c for c in fields if any(
                                   k in c.lower() for k in ("relev", "label", "class", "decis"))), None))
                for row in reader:
                    u = (row.get(url_field) or "").strip()
                    if not u:
                        continue
                    lab = (row.get(label_field) or "").strip().upper()
                    if lab == "PENDING":
                        continue
                    gold[u] = metrics.normalize_decision(lab)
            break
        except UnicodeDecodeError:
            continue
    return gold


if __name__ == "__main__":
    main()
