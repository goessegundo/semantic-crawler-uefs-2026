"""
Métricas de avaliação end-to-end do focused crawler — Etapa 7.

Opera sobre os CSVs de decisão já produzidos (formato novo com pre/post/download/
stored/custo/tempo) e sobre o gold humano. Todas as funções são puras e
testáveis. Nenhuma abordagem é escolhida automaticamente: apenas calculamos as
métricas (a seleção da melhor abordagem depende do gold e é decisão do pesquisador).

Definições (exigências §18-§20):
  B_i = páginas baixadas com sucesso pela abordagem i
  C_i = páginas retidas no corpus final (stored) pela abordagem i
  R   = páginas relevantes no gold (ACCEPT)
  G   = URLs anotadas no gold (ACCEPT ∪ REJECT)

  harvest_rate_download = |B ∩ R| / |B ∩ G|
  harvest_rate_final    = |C ∩ R| / |C ∩ G|
  pool_coverage         = |C ∩ R| / |R|
  f1_retrieval          = média harmônica(harvest_rate_final, pool_coverage)

URLs relevantes que a abordagem nunca encontrou NÃO são falsos negativos do
classificador — são ausência de cobertura do crawler.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

_TRUE = {"true", "1", "sim", "yes"}


def normalize_decision(dec: Optional[str]) -> Optional[str]:
    if dec is None:
        return None
    d = str(dec).strip().upper()
    if d in ("", "N/A", "NA", "NONE", "NULL"):
        return None
    if d in ("ACCEPT", "VERDADEIRO", "TRUE", "SIM", "YES", "RELEVANTE", "1"):
        return "ACCEPT"
    if d in ("REJECT", "FALSO", "FALSE", "NAO", "NÃO", "IRRELEVANTE", "0"):
        return "REJECT"
    return None


def _to_float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _to_int(v) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def load_rows(path: str | Path) -> List[Dict]:
    """
    Lê um decisions_*.csv (novo formato, com compatibilidade para o antigo) e
    normaliza os campos necessários para as métricas.
    """
    rows: List[Dict] = []
    with Path(path).open(newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for r in reader:
            url = (r.get("url") or "").strip()
            if not url:
                continue
            pre_dec = normalize_decision(r.get("pre_decision") or r.get("decision"))
            post_dec = normalize_decision(r.get("post_decision") or r.get("decision_page"))
            pre_status = (r.get("pre_status") or "").strip().upper()
            if not pre_status:  # CSV antigo: infere COMPLETED quando há decisão
                pre_status = "COMPLETED" if pre_dec is not None else "FAILED"
            post_status = (r.get("post_status") or "").strip().upper()
            download_status = (r.get("download_status") or "").strip().upper()
            stored_raw = (r.get("stored") or "").strip().lower()
            if r.get("stored") is None:  # CSV antigo: aproxima retenção pela pré-decisão
                stored = (pre_dec == "ACCEPT")
            else:
                stored = stored_raw in _TRUE
            rows.append({
                "url": url,
                "pre_decision": pre_dec,
                "pre_status": pre_status,
                "pre_reason": (r.get("pre_reason") or "").strip(),
                "download_status": download_status,
                "download_reason": (r.get("download_reason") or "").strip(),
                "post_decision": post_dec,
                "post_status": post_status,
                "post_reason": (r.get("post_reason") or "").strip(),
                "stored": stored,
                "language": (r.get("language") or "").strip().lower(),
                "pre_score": _to_float(r.get("pre_score") or r.get("score")),
                "post_score": _to_float(r.get("post_score") or r.get("score_page")),
                "pre_cost": _to_float(r.get("pre_cost")),
                "post_cost": _to_float(r.get("post_cost")),
                "total_url_ms": _to_int(r.get("total_url_ms")),
            })
    return rows


def frange(start: float, stop: float, step: float) -> List[float]:
    """Sequência de limiares [start, stop] com passo (inclusivo no fim)."""
    out, v = [], start
    while v <= stop + 1e-9:
        out.append(round(v, 6))
        v += step
    return out


def threshold_sweep(
    scored: List[Tuple[str, float]],
    gold: Dict[str, Optional[str]],
    thresholds: List[float],
) -> List[Dict]:
    """
    Varre limiares sobre scores contínuos (ontologia/embedding) e calcula
    Precision/Recall/F1/Accuracy vs gold a cada limiar.

    scored: lista de (url, score). Só URLs anotadas no gold entram no cálculo.
    Aplicável apenas a abordagens com score contínuo — LLM (binário) não.
    """
    items = [(s, gold[u]) for (u, s) in scored
             if u in gold and gold[u] in ("ACCEPT", "REJECT")]
    out: List[Dict] = []
    for t in thresholds:
        tp = fp = fn = tn = 0
        for score, g in items:
            pred = "ACCEPT" if score >= t else "REJECT"
            if pred == "ACCEPT" and g == "ACCEPT":
                tp += 1
            elif pred == "ACCEPT" and g == "REJECT":
                fp += 1
            elif pred == "REJECT" and g == "ACCEPT":
                fn += 1
            else:
                tn += 1
        prec, rec, f1 = _prf(tp, fp, fn)
        total = tp + fp + fn + tn
        out.append({
            "threshold": round(t, 4),
            "precision": prec, "recall": rec, "f1": f1,
            "accuracy": (tp + tn) / total if total else 0.0,
            "n_accept": tp + fp, "n_eval": total,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        })
    return out


def best_threshold(sweep: List[Dict]) -> Optional[Dict]:
    """Ponto de operação que maximiza F1 (desempate por recall)."""
    if not sweep:
        return None
    return max(sweep, key=lambda r: (r["f1"], r["recall"]))


def best_by_recall(sweep: List[Dict], min_precision: float = 0.5) -> Optional[Dict]:
    """
    Alternativa favorável a recall: maior recall entre os pontos com
    precisão >= min_precision (desempate por F1). Se nenhum ponto atinge
    min_precision, recai sobre todo o sweep (mesmo com precisão baixa) —
    para não ocultar a curva quando ela é ruim em toda a faixa.
    """
    if not sweep:
        return None
    candidates = [r for r in sweep if r["precision"] >= min_precision] or sweep
    return max(candidates, key=lambda r: (r["recall"], r["f1"]))


def best_by_precision(sweep: List[Dict], min_recall: float = 0.5) -> Optional[Dict]:
    """
    Alternativa favorável a precisão: maior precisão entre os pontos com
    recall >= min_recall (desempate por F1). Mesmo fallback de best_by_recall
    quando nenhum ponto atinge o mínimo.
    """
    if not sweep:
        return None
    candidates = [r for r in sweep if r["recall"] >= min_recall] or sweep
    return max(candidates, key=lambda r: (r["precision"], r["f1"]))


def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1


def _harmonic(a: float, b: float) -> float:
    return 2 * a * b / (a + b) if (a + b) > 0 else 0.0


def _gold_sets(gold: Dict[str, Optional[str]]) -> Tuple[Set[str], Set[str], Set[str]]:
    annotated = {u for u, l in gold.items() if l in ("ACCEPT", "REJECT")}
    relevant = {u for u, l in gold.items() if l == "ACCEPT"}
    irrelevant = {u for u, l in gold.items() if l == "REJECT"}
    return annotated, relevant, irrelevant


def _confusion(pairs) -> Tuple[int, int, int, int]:
    tp = fp = fn = tn = 0
    for pred, ref in pairs:
        if pred == "ACCEPT" and ref == "ACCEPT":
            tp += 1
        elif pred == "ACCEPT" and ref == "REJECT":
            fp += 1
        elif pred == "REJECT" and ref == "ACCEPT":
            fn += 1
        elif pred == "REJECT" and ref == "REJECT":
            tn += 1
    return tp, fp, fn, tn


def pre_metrics(rows: List[Dict], gold: Dict[str, Optional[str]]) -> Dict:
    total = len(rows)
    completed = [r for r in rows if r["pre_status"] == "COMPLETED"]
    failed = [r for r in rows if r["pre_status"] == "FAILED"]
    accepted = [r for r in completed if r["pre_decision"] == "ACCEPT"]

    pairs = [(r["pre_decision"], gold[r["url"]])
             for r in completed
             if r["url"] in gold and gold[r["url"]] in ("ACCEPT", "REJECT")
             and r["pre_decision"] in ("ACCEPT", "REJECT")]
    tp, fp, fn, tn = _confusion(pairs)
    prec, rec, f1 = _prf(tp, fp, fn)
    acc = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) else 0.0

    return {
        "n_processed": total,
        "acceptance_rate": len(accepted) / len(completed) if completed else 0.0,
        "precision_pre": prec,
        "recall_pre": rec,
        "f1_pre": f1,
        "accuracy_pre": acc,
        "decision_coverage": len(completed) / total if total else 0.0,
        "technical_failure_rate": len(failed) / total if total else 0.0,
        "n_evaluated_vs_gold": len(pairs),
    }


def post_observed_metrics(rows: List[Dict], gold: Dict[str, Optional[str]]) -> Dict:
    post = [r for r in rows if r["post_status"] == "COMPLETED"]
    pairs = [(r["post_decision"], gold[r["url"]])
             for r in post
             if r["url"] in gold and gold[r["url"]] in ("ACCEPT", "REJECT")
             and r["post_decision"] in ("ACCEPT", "REJECT")]
    tp, fp, fn, tn = _confusion(pairs)
    prec, rec, f1 = _prf(tp, fp, fn)
    return {
        "precision_post_observed": prec,
        "recall_post_observed": rec,
        "f1_post_observed": f1,
        "n_post_classified": len(post),
        "n_evaluated_vs_gold": len(pairs),
    }


def end_to_end_metrics(rows: List[Dict], gold: Dict[str, Optional[str]]) -> Dict:
    annotated, relevant, irrelevant = _gold_sets(gold)
    B = {r["url"] for r in rows if r["download_status"] == "COMPLETED"}
    C = {r["url"] for r in rows if r["stored"]}

    BR, CR = B & relevant, C & relevant
    B_ann, C_ann = B & annotated, C & annotated

    harvest_download = len(BR) / len(B_ann) if B_ann else 0.0
    harvest_final = len(CR) / len(C_ann) if C_ann else 0.0
    coverage = len(CR) / len(relevant) if relevant else 0.0
    f1_retrieval = _harmonic(harvest_final, coverage)

    total_cost = sum(r["pre_cost"] + r["post_cost"] for r in rows)
    total_time = sum(r["total_url_ms"] for r in rows)
    n_rel_ret = len(CR)

    return {
        "downloaded": len(B),
        "retained": len(C),
        "harvest_rate_download": harvest_download,
        "harvest_rate_final": harvest_final,
        "pool_coverage": coverage,
        "f1_retrieval": f1_retrieval,
        "relevant_pages_downloaded": len(BR),
        "relevant_pages_retained": len(CR),
        "irrelevant_pages_retained": len(C & irrelevant),
        "unique_relevant_pages": len(CR),
        "cost_per_relevant_page": (total_cost / n_rel_ret) if n_rel_ret else None,
        "time_per_relevant_page_ms": (total_time / n_rel_ret) if n_rel_ret else None,
        "total_estimated_cost": round(total_cost, 6),
    }


def post_effect_metrics(rows: List[Dict], gold: Dict[str, Optional[str]]) -> Dict:
    annotated, relevant, irrelevant = _gold_sets(gold)
    B = {r["url"] for r in rows if r["download_status"] == "COMPLETED"}
    C = {r["url"] for r in rows if r["stored"]}

    BR, CR = B & relevant, C & relevant
    B_ann, C_ann = B & annotated, C & annotated

    precision_before = len(BR) / len(B_ann) if B_ann else 0.0
    precision_after = len(CR) / len(C_ann) if C_ann else 0.0
    coverage_before = len(BR) / len(relevant) if relevant else 0.0
    coverage_after = len(CR) / len(relevant) if relevant else 0.0

    removed = B - C
    return {
        "precision_before_post": precision_before,
        "precision_after_post": precision_after,
        "coverage_before_post": coverage_before,
        "coverage_after_post": coverage_after,
        "delta_precision": precision_after - precision_before,
        "delta_coverage": coverage_after - coverage_before,
        "relevant_pages_removed_by_post": len(removed & relevant),
        "irrelevant_pages_removed_by_post": len(removed & irrelevant),
    }


def technical_failure_breakdown(rows: List[Dict]) -> Dict:
    """
    Conta ocorrências de falha técnica/PENDENTE por MOTIVO (reason), separadas
    por etapa (pré-classificação, download, pós-classificação).

    PENDENTE (status="FAILED" em pre_status/download_status/post_status) NUNCA
    entra nas métricas temáticas (precision/recall/F1/harvest rate) — esta
    função existe apenas para auditoria/relatório de quantas ocorrências há e
    por qual motivo (ex.: empty_text, blocked_or_gated, insufficient_content,
    HTTP4xx/5xx, exception).
    """
    by_stage: Dict[str, Dict[str, int]] = {"pre": {}, "download": {}, "post": {}}
    total = 0
    for r in rows:
        for stage, status_key, reason_key in (
            ("pre", "pre_status", "pre_reason"),
            ("download", "download_status", "download_reason"),
            ("post", "post_status", "post_reason"),
        ):
            if r.get(status_key) != "FAILED":
                continue
            reason = r.get(reason_key) or "unknown"
            by_stage[stage][reason] = by_stage[stage].get(reason, 0) + 1
            total += 1
    return {"total_occurrences": total, "by_stage": by_stage}


def approach_report(rows: List[Dict], gold: Dict[str, Optional[str]]) -> Dict:
    """Relatório consolidado de uma abordagem contra o gold."""
    return {
        "pre": pre_metrics(rows, gold),
        "post_observed": post_observed_metrics(rows, gold),
        "end_to_end": end_to_end_metrics(rows, gold),
        "post_effect": post_effect_metrics(rows, gold),
        "technical_failures": technical_failure_breakdown(rows),
    }
