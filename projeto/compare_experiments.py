#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Compara resultados de múltiplos experimentos independentes entre si.

Útil para analisar o impacto de variáveis de configuração — por exemplo,
arquivo representativo único vs. arquivos distintos por abordagem.

Cada experimento é um diretório produzido por run_experiments.py e deve
conter um manifest.json e subdiretórios onto/, llm/, emb/ com decisions_*.csv.

Saídas em --output:
  cross_metrics.csv        — métricas por abordagem × experimento
  cross_metrics.json       — idem em JSON
  rep_sensitivity.csv      — comparação direta LLM e Embedding entre experimentos
  report_comparison.md     — relatório narrativo da comparação

Uso:
  python compare_experiments.py \\
      --experiments experimento_01 experimento_02 \\
      --labels "Arquivo único" "Arquivos distintos" \\
      --relevance-judgments relevance_judgments.csv \\
      --output out_compare
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from evaluate_runs import (
    load_decisions_from_csv,
    load_relevance_judgments,
    compute_confusion,
    compute_metrics,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_csv(directory: Path) -> Optional[Path]:
    csvs = sorted(directory.glob("decisions_*.csv"), key=lambda p: p.stat().st_mtime)
    return csvs[-1] if csvs else None


def _load_manifest(exp_dir: Path) -> dict:
    manifest_path = exp_dir / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {}


def _rep_label(rep_file: Optional[str]) -> str:
    """Extrai o nome do arquivo representativo para exibição."""
    if not rep_file:
        return "—"
    return Path(rep_file).name


# ---------------------------------------------------------------------------
# Coleta de métricas por experimento × abordagem
# ---------------------------------------------------------------------------

def _collect_from_dir(exp_dir: Path, label: str, gold: dict) -> list[dict]:
    """
    Coleta métricas de um único diretório.

    Dois casos:
    - Diretório de experimento completo (tem manifest.json com chave 'approaches')
    - Diretório de variante avulso (tem decisions_*.csv diretamente)
    """
    rows = []
    manifest = _load_manifest(exp_dir)
    approaches = manifest.get("approaches", {})

    if approaches:
        # Experimento completo — itera sobre todas as abordagens registradas
        for key, info in approaches.items():
            rows += _metrics_row(label, key, info, gold)
    else:
        # Diretório de variante avulso — procura decisions_*.csv diretamente
        csv_path = _find_csv(exp_dir)
        if csv_path:
            # Infere o modo pelo nome do diretório
            dname = exp_dir.name
            mode = "llm" if dname.startswith("llm") else \
                   "embedding" if dname.startswith("emb") else \
                   "ontology" if dname.startswith("onto") else dname
            info = {
                "mode": mode,
                "output_dir": str(exp_dir),
                "decisions_csv": str(csv_path),
                "rep_file": None,
                "rep_stem": dname,
            }
            rows += _metrics_row(label, dname, info, gold)

    return rows


def _metrics_row(label: str, key: str, info: dict, gold: dict) -> list[dict]:
    csv_path = info.get("decisions_csv")
    if not csv_path or not Path(csv_path).exists():
        return []

    decisions = load_decisions_from_csv(csv_path)
    pred = {url: d["decision"] for url, d in decisions.items()}

    total = len(pred)
    accepted = sum(1 for v in pred.values() if v == "ACCEPT")
    rejected = sum(1 for v in pred.values() if v == "REJECT")
    accept_rate = accepted / total if total else 0.0

    mode = info.get("mode", key.split("_")[0])
    row: dict = {
        "experiment": label,
        "variant": key,
        "mode": mode,
        "rep_file": _rep_label(info.get("rep_file")),
        "total_urls": total,
        "accepted": accepted,
        "rejected": rejected,
        "accept_rate": round(accept_rate, 4),
    }

    if gold:
        urls = list(pred.keys())
        conf, n_urls, n_acc, n_rej = compute_confusion(pred, gold, urls)
        metrics = compute_metrics(conf, n_urls, n_acc, n_rej)
        row.update({
            "precision": round(metrics.get("Precision", 0.0), 4),
            "recall":    round(metrics.get("Recall",    0.0), 4),
            "f1":        round(metrics.get("F1",        0.0), 4),
            "accuracy":  round(metrics.get("Accuracy",  0.0), 4),
            "tp": conf["TP"],
            "fp": conf["FP"],
            "fn": conf["FN"],
            "tn": conf["TN"],
        })

    return [row]


def collect_metrics(
    exp_dirs: list[Path],
    labels: list[str],
    gold_path: Optional[str],
) -> list[dict]:
    """
    Retorna lista de dicts, um por (experimento/variante, abordagem), com métricas
    calculadas contra o gold (quando fornecido) ou apenas descritivas.
    """
    gold = load_relevance_judgments(gold_path) if gold_path else {}

    rows = []
    for exp_dir, label in zip(exp_dirs, labels):
        rows += _collect_from_dir(exp_dir, label, gold)

    return rows




# ---------------------------------------------------------------------------
# Relatório Markdown
# ---------------------------------------------------------------------------

def _md_table(headers: list[str], rows: list[dict]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(h, "—")) for h in headers) + " |")
    return "\n".join(lines)


def build_report(
    rows: list[dict],
    labels: list[str],
    gold_path: Optional[str],
) -> str:
    has_gold = gold_path is not None and any("precision" in r for r in rows)

    lines = [
        "# Comparação entre Experimentos",
        "",
        f"Experimentos analisados: {', '.join(f'**{l}**' for l in labels)}",
        "",
    ]

    if gold_path:
        lines += [f"Gold standard: `{Path(gold_path).name}`", ""]

    # Tabela geral
    lines += ["## Visão Geral", ""]
    base_cols = ["experiment", "variant", "mode", "rep_file", "total_urls",
                 "accepted", "rejected", "accept_rate"]
    metric_cols = ["precision", "recall", "f1", "accuracy"] if has_gold else []
    lines.append(_md_table(base_cols + metric_cols, rows))
    lines.append("")

    # Análise de sensibilidade por modo (quando há mais de uma variante do mesmo modo)
    for mode in ("llm", "embedding"):
        subset = [r for r in rows if r.get("mode") == mode]
        if len(subset) < 2:
            continue
        lines += [f"## Sensibilidade do Texto Representativo — {mode.upper()}", ""]
        lines.append(
            "Comparação direta do mesmo modo com diferentes arquivos representativos:"
        )
        lines.append("")
        cols = ["experiment", "variant", "rep_file", "total_urls", "accept_rate"]
        if has_gold:
            cols += ["precision", "recall", "f1"]
        lines.append(_md_table(cols, subset))
        lines.append("")

        if has_gold:
            f1_values = [(r["variant"], r.get("f1", 0.0)) for r in subset]
            best = max(f1_values, key=lambda x: x[1])
            lines.append(
                f"> Melhor F1 para {mode.upper()}: **{best[0]}** (F1 = {best[1]:.4f})"
            )
            lines.append("")

    # Delta entre experimentos (quando há exatamente 2 experimentos com mesmas variantes)
    if len(labels) == 2 and has_gold:
        variants_e1 = {r["variant"] for r in rows if r["experiment"] == labels[0]}
        variants_e2 = {r["variant"] for r in rows if r["experiment"] == labels[1]}
        common_variants = variants_e1 & variants_e2
        if common_variants:
            lines += ["## Delta entre Configurações", ""]
            lines.append(
                "Diferença de métricas (Experimento 2 − Experimento 1) por variante:"
            )
            lines.append("")
            delta_rows = []
            for variant in sorted(common_variants):
                e1 = next((r for r in rows if r["experiment"] == labels[0]
                           and r["variant"] == variant), None)
                e2 = next((r for r in rows if r["experiment"] == labels[1]
                           and r["variant"] == variant), None)
                if e1 and e2:
                    delta_rows.append({
                        "variant": variant,
                        "mode": e1.get("mode", ""),
                        "Δ precision": round(e2.get("precision", 0) - e1.get("precision", 0), 4),
                        "Δ recall":    round(e2.get("recall",    0) - e1.get("recall",    0), 4),
                        "Δ f1":        round(e2.get("f1",        0) - e1.get("f1",        0), 4),
                        "Δ accept_rate": round(
                            e2.get("accept_rate", 0) - e1.get("accept_rate", 0), 4),
                    })
            lines.append(
                _md_table(["variant", "mode", "Δ precision", "Δ recall",
                           "Δ f1", "Δ accept_rate"], delta_rows)
            )
        lines.append("")

    lines += [
        "---",
        "",
        "> Gerado por `compare_experiments.py`.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="Compara métricas de múltiplos experimentos independentes."
    )
    p.add_argument(
        "--experiments", nargs="+", required=True,
        help="Diretórios de experimento (produzidos por run_experiments.py).",
    )
    p.add_argument(
        "--labels", nargs="+",
        help="Rótulos para cada experimento (mesma ordem). "
             "Default: nome do diretório.",
    )
    p.add_argument(
        "--relevance-judgments",
        help="CSV de classificação manual para cálculo de métricas.",
    )
    p.add_argument(
        "--output", default="out_compare",
        help="Diretório de saída (default: out_compare).",
    )
    a = p.parse_args()

    exp_dirs = [Path(e) for e in a.experiments]
    labels = a.labels if a.labels else [d.name for d in exp_dirs]

    if len(labels) != len(exp_dirs):
        p.error("--labels deve ter o mesmo número de entradas que --experiments.")

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n[COMPARE] Experimentos: {[str(d) for d in exp_dirs]}")
    print(f"[COMPARE] Rótulos:      {labels}")

    rows = collect_metrics(exp_dirs, labels, a.relevance_judgments)

    if not rows:
        print("[COMPARE] Nenhum resultado encontrado. Verifique os diretórios.")
        return

    # CSV principal
    cross_csv = out / "cross_metrics.csv"
    fieldnames = list(rows[0].keys())
    with cross_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[COMPARE] Salvo: {cross_csv}")

    # JSON principal
    cross_json = out / "cross_metrics.json"
    cross_json.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[COMPARE] Salvo: {cross_json}")

    # Sensibilidade: LLM e Embedding
    sens_rows = [r for r in rows if r.get("mode", r.get("approach", "")) in ("llm", "embedding")]
    if sens_rows:
        sens_csv = out / "rep_sensitivity.csv"
        with sens_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
            writer.writeheader()
            writer.writerows(sens_rows)
        print(f"[COMPARE] Salvo: {sens_csv}")

    # Relatório Markdown
    md = build_report(rows, labels, a.relevance_judgments)
    md_path = out / "report_comparison.md"
    md_path.write_text(md, encoding="utf-8")
    print(f"[COMPARE] Salvo: {md_path}")

    print(f"\n[COMPARE] Concluído. Saídas em: {out.resolve()}\n")


if __name__ == "__main__":
    main()
