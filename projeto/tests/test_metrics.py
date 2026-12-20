"""
Testes da Etapa 7 — métricas end-to-end (metrics.py).

Cenário controlado com uma abordagem e um gold, exercitando pré, pós observado,
end-to-end e efeito do pós-download. Inclui uma URL relevante que a abordagem
nunca encontrou (ausência de cobertura, não falso negativo).
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from focused_crawler import metrics


def _row(url, pre, dl, post, stored, pre_status="COMPLETED", post_status=None,
         pre_cost=0.0, t=100):
    return {
        "url": url, "pre_decision": pre, "pre_status": pre_status,
        "download_status": dl, "post_decision": post,
        "post_status": post_status or ("COMPLETED" if post else "NOT_RUN"),
        "stored": stored, "pre_cost": pre_cost, "post_cost": 0.0, "total_url_ms": t,
    }


ROWS = [
    _row("u1", "ACCEPT", "COMPLETED", "ACCEPT", True),    # relevante, retido
    _row("u2", "ACCEPT", "COMPLETED", "REJECT", False),   # relevante, removido no pós
    _row("u3", "ACCEPT", "COMPLETED", "REJECT", False),   # irrelevante, removido no pós
    _row("u5", "REJECT", "NOT_RUN", None, False),         # fora do gold
    _row("u6", None, "NOT_RUN", None, False, pre_status="FAILED"),  # falha técnica
]
GOLD = {"u1": "ACCEPT", "u2": "ACCEPT", "u3": "REJECT", "u4": "ACCEPT"}  # u4 nunca achada


def test_pre_metrics():
    m = metrics.pre_metrics(ROWS, GOLD)
    assert m["acceptance_rate"] == pytest.approx(3 / 4)
    assert m["decision_coverage"] == pytest.approx(4 / 5)
    assert m["technical_failure_rate"] == pytest.approx(1 / 5)
    assert m["precision_pre"] == pytest.approx(2 / 3)
    assert m["recall_pre"] == pytest.approx(1.0)
    assert m["f1_pre"] == pytest.approx(0.8)


def test_post_observed_metrics():
    m = metrics.post_observed_metrics(ROWS, GOLD)
    assert m["precision_post_observed"] == pytest.approx(1.0)
    assert m["recall_post_observed"] == pytest.approx(0.5)
    assert m["f1_post_observed"] == pytest.approx(2 / 3)


def test_end_to_end_metrics():
    m = metrics.end_to_end_metrics(ROWS, GOLD)
    assert m["downloaded"] == 3
    assert m["retained"] == 1
    assert m["harvest_rate_download"] == pytest.approx(2 / 3)
    assert m["harvest_rate_final"] == pytest.approx(1.0)
    assert m["pool_coverage"] == pytest.approx(1 / 3)          # u4 nunca achada reduz cobertura
    assert m["f1_retrieval"] == pytest.approx(0.5)
    assert m["relevant_pages_downloaded"] == 2
    assert m["relevant_pages_retained"] == 1
    assert m["irrelevant_pages_retained"] == 0
    assert m["cost_per_relevant_page"] == pytest.approx(0.0)
    assert m["time_per_relevant_page_ms"] == pytest.approx(500.0)


def test_post_effect_metrics():
    m = metrics.post_effect_metrics(ROWS, GOLD)
    assert m["precision_before_post"] == pytest.approx(2 / 3)
    assert m["precision_after_post"] == pytest.approx(1.0)
    assert m["delta_precision"] == pytest.approx(1 / 3)
    assert m["coverage_before_post"] == pytest.approx(2 / 3)
    assert m["coverage_after_post"] == pytest.approx(1 / 3)
    assert m["delta_coverage"] == pytest.approx(-1 / 3)
    assert m["relevant_pages_removed_by_post"] == 1     # u2
    assert m["irrelevant_pages_removed_by_post"] == 1   # u3


def test_load_rows_novo_formato(tmp_path):
    csv_path = tmp_path / "decisions_x.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "url", "pre_decision", "pre_status", "download_status",
            "post_decision", "post_status", "stored", "pre_cost", "post_cost", "total_url_ms"])
        w.writeheader()
        w.writerow({"url": "http://a", "pre_decision": "ACCEPT", "pre_status": "COMPLETED",
                    "download_status": "COMPLETED", "post_decision": "ACCEPT",
                    "post_status": "COMPLETED", "stored": "True",
                    "pre_cost": "0.001", "post_cost": "0.002", "total_url_ms": "150"})
    rows = metrics.load_rows(csv_path)
    assert len(rows) == 1
    r = rows[0]
    assert r["pre_decision"] == "ACCEPT"
    assert r["stored"] is True
    assert r["pre_cost"] == pytest.approx(0.001)
    assert r["total_url_ms"] == 150


def test_frange_inclui_extremos():
    assert metrics.frange(0.0, 1.0, 0.5) == [0.0, 0.5, 1.0]


def test_threshold_sweep_e_best():
    scored = [("u1", 0.9), ("u2", 0.4), ("u3", 0.1)]
    gold = {"u1": "ACCEPT", "u2": "ACCEPT", "u3": "REJECT"}
    sweep = metrics.threshold_sweep(scored, gold, [0.0, 0.5, 1.0])
    assert len(sweep) == 3

    at0 = next(r for r in sweep if r["threshold"] == 0.0)
    assert at0["precision"] == pytest.approx(2 / 3)
    assert at0["recall"] == pytest.approx(1.0)

    at05 = next(r for r in sweep if r["threshold"] == 0.5)
    assert at05["precision"] == pytest.approx(1.0)
    assert at05["recall"] == pytest.approx(0.5)

    best = metrics.best_threshold(sweep)
    assert best["threshold"] == 0.0        # maximiza F1
    assert best["f1"] == pytest.approx(0.8)


def test_threshold_sweep_ignora_fora_do_gold():
    scored = [("u1", 0.9), ("ux", 0.9)]     # ux não está no gold
    gold = {"u1": "ACCEPT"}
    sweep = metrics.threshold_sweep(scored, gold, [0.5])
    assert sweep[0]["n_eval"] == 1


def test_load_rows_formato_antigo_infere(tmp_path):
    """CSV antigo (sem pre_status/stored) — infere a partir de decision."""
    csv_path = tmp_path / "decisions_old.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["url", "decision", "decision_page"])
        w.writeheader()
        w.writerow({"url": "http://a", "decision": "ACCEPT", "decision_page": "REJECT"})
    rows = metrics.load_rows(csv_path)
    r = rows[0]
    assert r["pre_status"] == "COMPLETED"
    assert r["pre_decision"] == "ACCEPT"
    assert r["stored"] is True     # aproxima retenção pela pré-decisão
