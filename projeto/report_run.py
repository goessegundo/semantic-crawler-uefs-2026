#!/usr/bin/env python
"""
Gera um relatório de execução do focused crawler a partir dos arquivos de saída.

Lê:
  - decisions_*.csv   (obrigatório)
  - structured_*.jsonl (opcional — enriquece o relatório com entidades e sentenças)
  - summary_metrics.json (opcional — inclui tabela de métricas comparativas)

Saída: Markdown (.md) + resumo no terminal.

Uso:
  python report_run.py \\
      --decisions out_llm/decisions_XYZ.csv \\
      --structured out_llm/structured_XYZ.jsonl \\
      --metrics out_eval/summary_metrics.json \\
      --output out_llm/report_XYZ.md \\
      --title "Execução Ontologia+LLM – Seed: autismo TEA"
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Leitura dos arquivos de entrada
# ---------------------------------------------------------------------------

def _read_decisions(path: Path) -> List[Dict[str, str]]:
    rows = []
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def _read_structured(path: Path) -> List[Dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def _read_metrics(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Seções do relatório
# ---------------------------------------------------------------------------

def _detect_mode(rows: List[Dict]) -> str:
    """Retorna o modo detectado pelo campo 'mode' (novo formato) ou pelas colunas legadas."""
    modes = {r.get("mode", "").lower() for r in rows if r.get("mode")}
    if modes:
        return ", ".join(sorted(modes))
    # fallback legado
    found = []
    if any(r.get("decision_onto") not in ("", None, "N/A") for r in rows):
        found.append("Ontologia")
    if any(r.get("decision_llm") not in ("", None, "N/A") for r in rows):
        found.append("LLM")
    if any(r.get("decision_emb") not in ("", None, "N/A") for r in rows):
        found.append("Embedding")
    return ", ".join(found) or "N/D"


def _row_decision(r: Dict) -> str:
    """Retorna a decisão de URL do row, suportando formato novo e legado."""
    # Novo formato: coluna 'decision'
    d = r.get("decision", "")
    if d:
        return d.upper()
    # Legado: decision_onto / decision_llm / decision_emb
    for col in ("decision_onto", "decision_llm", "decision_emb"):
        v = r.get(col, "")
        if v and v.upper() in ("ACCEPT", "REJECT"):
            return v.upper()
    return "N/A"


def _row_score(r: Dict) -> float:
    """Retorna o melhor score numérico disponível no row."""
    for col in ("score", "score_onto", "score_emb", "score_page"):
        try:
            v = float(r.get(col, 0) or 0)
            if v > 0:
                return v
        except (ValueError, TypeError):
            pass
    return 0.0


def _section_header(rows: List[Dict], title: str, run_id: str) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    n = len(rows)

    approaches = _detect_mode(rows)
    depths = sorted({int(r.get("depth", 0)) for r in rows if r.get("depth", "") != ""})

    lines = [
        f"# {title}",
        "",
        f"**Gerado em:** {now}  ",
        f"**Run ID:** {run_id}  ",
        f"**Abordagens:** {approaches}  ",
        f"**Total de URLs processadas:** {n}  ",
        f"**Profundidades exploradas:** {depths}  ",
        "",
    ]
    return "\n".join(lines)


def _section_accept_rates(rows: List[Dict]) -> str:
    n = len(rows)
    if n == 0:
        return ""

    lines = ["## Taxas de Aceitação\n"]
    lines.append("| Abordagem | ACCEPT | REJECT | N/A | Taxa Aceitação |")
    lines.append("|-----------|-------:|-------:|----:|---------------:|")

    # Novo formato: coluna única 'decision' + campo 'mode'
    if any(r.get("decision") for r in rows):
        # agrupa por mode se houver múltiplos (execução legada multi-modo)
        mode_groups: Dict[str, List[str]] = defaultdict(list)
        for r in rows:
            m = r.get("mode") or "URL"
            mode_groups[m].append(_row_decision(r))
        for mode, vals in sorted(mode_groups.items()):
            label = {"ontology": "Ontologia", "llm": "LLM",
                     "embedding": "Embedding"}.get(mode, mode.capitalize())
            acc = vals.count("ACCEPT")
            rej = vals.count("REJECT")
            na  = sum(1 for v in vals if v not in ("ACCEPT", "REJECT"))
            rate = f"{acc/len(vals):.1%}"
            lines.append(f"| {label} | {acc} | {rej} | {na} | {rate} |")
    else:
        # Formato legado: colunas separadas por abordagem
        for col, label in [
            ("decision_onto", "Ontologia"),
            ("decision_llm", "LLM"),
            ("decision_emb", "Embedding"),
        ]:
            vals = [r.get(col, "").upper() for r in rows]
            if all(v in ("", "N/A") for v in vals):
                continue
            acc = vals.count("ACCEPT")
            rej = vals.count("REJECT")
            na  = sum(1 for v in vals if v not in ("ACCEPT", "REJECT"))
            rate = f"{acc/n:.1%}" if n else "—"
            lines.append(f"| {label} | {acc} | {rej} | {na} | {rate} |")

    # Classificador de página (ambos os formatos)
    page_vals = [r.get("decision_page", "").upper() for r in rows]
    if any(v in ("ACCEPT", "REJECT") for v in page_vals):
        acc = page_vals.count("ACCEPT")
        rej = page_vals.count("REJECT")
        na  = sum(1 for v in page_vals if v not in ("ACCEPT", "REJECT"))
        rate = f"{acc/n:.1%}"
        lines.append(f"| Classificador de Página | {acc} | {rej} | {na} | {rate} |")

    lines.append("")
    return "\n".join(lines)


def _section_score_distribution(rows: List[Dict]) -> str:
    lines = ["## Distribuição de Scores\n"]
    lines.append("| Abordagem | Mín | Média | Máx |")
    lines.append("|-----------|----:|------:|----:|")

    for col, label in [
        ("score", "Score URL"),
        ("score_onto", "Ontologia"),
        ("score_emb", "Embedding"),
        ("score_page", "Classificador Página"),
    ]:
        vals = []
        for r in rows:
            try:
                v = float(r.get(col, ""))
                if v > 0:
                    vals.append(v)
            except (ValueError, TypeError):
                pass
        if not vals:
            continue
        lines.append(
            f"| {label} | {min(vals):.3f} | {sum(vals)/len(vals):.3f} | {max(vals):.3f} |"
        )

    lines.append("")
    return "\n".join(lines)


def _section_top_urls(rows: List[Dict], top_n: int = 15) -> str:
    mode_label = _detect_mode(rows)
    lines = [f"## Top {top_n} URLs Aceitas — {mode_label}\n"]

    accepted = [r for r in rows if _row_decision(r) == "ACCEPT"]
    accepted.sort(key=_row_score, reverse=True)

    if not accepted:
        lines.append("_Nenhuma URL aceita nesta execução._\n")
        return "\n".join(lines)

    # Novo formato: colunas simples
    if any(r.get("decision") for r in rows):
        lines.append("| # | URL | Score | Decisão | Profundidade |")
        lines.append("|---|-----|------:|:-------:|:------------:|")
        for i, r in enumerate(accepted[:top_n], 1):
            url = r.get("url", "")[:80]
            dep = r.get("depth", "—")
            sc = _row_score(r)
            score_str = f"{sc:.3f}" if sc > 0 else "—"
            dec = _row_decision(r)
            lines.append(f"| {i} | `{url}` | {score_str} | {dec} | {dep} |")
    else:
        # Formato legado
        lines.append("| # | URL | Onto | LLM | Emb | Profundidade |")
        lines.append("|---|-----|:----:|:---:|:---:|:------------:|")
        for i, r in enumerate(accepted[:top_n], 1):
            url = r.get("url", "")[:80]
            dO = r.get("decision_onto", "—")
            dL = r.get("decision_llm", "—")
            dE = r.get("decision_emb", "—")
            dep = r.get("depth", "—")
            sO = r.get("score_onto", "")
            try:
                sO = f"{float(sO):.3f}"
            except (ValueError, TypeError):
                sO = "—"
            lines.append(f"| {i} | `{url}` | {sO} ({dO}) | {dL} | {dE} | {dep} |")

    lines.append("")
    return "\n".join(lines)


def _section_entities(records: List[Dict]) -> str:
    if not records:
        return ""

    entity_counter: Counter = Counter()
    source_counter: Counter = Counter()
    lang_counter: Counter = Counter()

    for rec in records:
        for ent in rec.get("ontology_entities", []):
            entity_counter[ent] += 1
        src = rec.get("source_type", "")
        if src:
            source_counter[src] += 1
        lang = rec.get("language", "")
        if lang:
            lang_counter[lang] += 1

    lines = ["## Análise do Conteúdo Extraído\n"]
    lines.append(f"**Páginas com extração estruturada:** {len(records)}\n")

    # Distribuição por tipo de fonte
    lines.append("### Distribuição por Tipo de Fonte\n")
    lines.append("| Tipo | Páginas |")
    lines.append("|------|--------:|")
    for src, cnt in source_counter.most_common():
        lines.append(f"| {src} | {cnt} |")
    lines.append("")

    # Distribuição por idioma
    lines.append("### Distribuição por Idioma\n")
    lines.append("| Idioma | Páginas |")
    lines.append("|--------|--------:|")
    for lang, cnt in lang_counter.most_common():
        lines.append(f"| {lang} | {cnt} |")
    lines.append("")

    # Top entidades
    lines.append("### Top 25 Entidades TEA Identificadas\n")
    lines.append("| Entidade | Ocorrências |")
    lines.append("|----------|------------:|")
    for ent, cnt in entity_counter.most_common(25):
        lines.append(f"| {ent} | {cnt} |")
    lines.append("")

    # Amostra de sentenças-chave
    lines.append("### Amostra de Sentenças-Chave\n")
    samples = []
    for rec in records[:30]:
        for s in rec.get("key_sentences", [])[:2]:
            samples.append((rec.get("url", ""), s))
        if len(samples) >= 8:
            break
    for url, sent in samples[:8]:
        short_url = url.split("/")[2] if "/" in url else url
        lines.append(f"> *{sent[:150]}*  ")
        lines.append(f"> — `{short_url}`\n")
    lines.append("")

    return "\n".join(lines)


def _section_metrics(metrics: List[Dict]) -> str:
    if not metrics:
        return ""

    lines = ["## Métricas Comparativas\n"]
    lines.append(
        "| Pred | Ref | TP | FP | FN | TN | Precision | Recall | F1 | Accuracy | HR |"
    )
    lines.append(
        "|------|-----|---:|---:|---:|---:|----------:|-------:|---:|---------:|---:|"
    )

    for m in metrics:
        pred = m.get("pred", "")
        ref  = m.get("ref", "")
        tp   = m.get("TP", 0)
        fp   = m.get("FP", 0)
        fn   = m.get("FN", 0)
        tn   = m.get("TN", 0)
        prec = m.get("Precision", 0.0)
        rec  = m.get("Recall", 0.0)
        f1   = m.get("F1", 0.0)
        acc  = m.get("Accuracy", 0.0)
        hr   = m.get("HR", 0.0)
        lines.append(
            f"| {pred} | {ref} | {tp} | {fp} | {fn} | {tn} "
            f"| {prec:.3f} | {rec:.3f} | {f1:.3f} | {acc:.3f} | {hr:.3f} |"
        )

    lines.append("")
    return "\n".join(lines)


def _section_depth(rows: List[Dict]) -> str:
    depth_data: Dict[int, Dict[str, int]] = defaultdict(lambda: {"total": 0, "accept": 0})
    for r in rows:
        try:
            d = int(r.get("depth", 0))
        except (ValueError, TypeError):
            d = 0
        depth_data[d]["total"] += 1
        if _row_decision(r) == "ACCEPT":
            depth_data[d]["accept"] += 1

    if not depth_data:
        return ""

    lines = ["## Distribuição por Profundidade\n"]
    lines.append("| Profundidade | URLs | Aceitas | Taxa |")
    lines.append("|:------------:|-----:|--------:|-----:|")
    for d in sorted(depth_data):
        t = depth_data[d]["total"]
        a = depth_data[d]["accept"]
        rate = f"{a/t:.1%}" if t else "—"
        lines.append(f"| {d} | {t} | {a} | {rate} |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Geração do relatório
# ---------------------------------------------------------------------------

def generate_report(
    decisions_path: Path,
    structured_path: Optional[Path],
    metrics_path: Optional[Path],
    output_path: Path,
    title: str,
) -> None:
    rows = _read_decisions(decisions_path)
    run_id = decisions_path.stem.replace("decisions_", "")

    records: List[Dict] = []
    if structured_path and structured_path.exists():
        records = _read_structured(structured_path)

    metrics: List[Dict] = []
    if metrics_path and metrics_path.exists():
        metrics = _read_metrics(metrics_path)

    sections = [
        _section_header(rows, title, run_id),
        _section_accept_rates(rows),
        _section_score_distribution(rows),
        _section_depth(rows),
        _section_top_urls(rows),
        _section_entities(records),
        _section_metrics(metrics),
        "---\n\n*Relatório gerado automaticamente pelo focused crawler TEA.*\n",
    ]

    report = "\n".join(s for s in sections if s)
    output_path.write_text(report, encoding="utf-8")

    # Resumo no terminal
    n = len(rows)
    n_accept = sum(1 for r in rows if _row_decision(r) == "ACCEPT")
    print(f"[REPORT] {n} URLs | {n_accept} aceitas ({n_accept/n:.1%})" if n else "[REPORT] 0 URLs")
    print(f"[REPORT] Relatório salvo em: {output_path}")
    if records:
        print(f"[REPORT] Extração estruturada: {len(records)} registros")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="Gera relatório Markdown de uma execução do focused crawler."
    )
    p.add_argument(
        "--decisions", required=True,
        help="CSV de decisões gerado pelo runner (decisions_*.csv)."
    )
    p.add_argument(
        "--structured", default=None,
        help="JSONL de extração estruturada (structured_*.jsonl). Opcional."
    )
    p.add_argument(
        "--metrics", default=None,
        help="JSON de métricas comparativas (summary_metrics.json). Opcional."
    )
    p.add_argument(
        "--output", default=None,
        help="Arquivo Markdown de saída (default: mesmo diretório do CSV)."
    )
    p.add_argument(
        "--title", default="Relatório de Execução – Focused Crawler TEA",
        help="Título do relatório."
    )
    args = p.parse_args()

    decisions_path = Path(args.decisions)
    structured_path = Path(args.structured) if args.structured else None
    metrics_path = Path(args.metrics) if args.metrics else None

    if args.output:
        output_path = Path(args.output)
    else:
        rid = decisions_path.stem.replace("decisions_", "")
        output_path = decisions_path.parent / f"report_{rid}.md"

    generate_report(
        decisions_path=decisions_path,
        structured_path=structured_path,
        metrics_path=metrics_path,
        output_path=output_path,
        title=args.title,
    )


if __name__ == "__main__":
    main()
