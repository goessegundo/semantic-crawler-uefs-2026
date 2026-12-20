"""
E2E-6 — testes do orçamento financeiro (max_api_cost_usd) como critério de
parada em CrawlerPipeline.run(). Cobre: limite básico, atomicidade por
visita (URL+Página da mesma visita sempre completos), overshoot máximo
estrutural, contabilização de URL REJECT (sem chamada de Página), e
mapeamento de stop_reason. Não realiza rede — os scorers de teste simulam
LLMCall com custo determinístico diretamente no TelemetryCollector, como o
LLMScorer real faria via _record_call.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from focused_crawler.downloader import DownloadResult
from focused_crawler.telemetry import LLMCall, TelemetryCollector
import runner


class _URLScorer:
    """Simula LLMScorer.classify_url — registra 1 LLMCall (stage=pre) por
    chamada, com custo de orçamento determinístico (custo_url)."""

    def __init__(self, mapping, telemetry, custo_url):
        self.mapping = mapping
        self.telemetry = telemetry
        self.custo_url = custo_url

    def classify_url(self, url, ctx):
        v = self.mapping.get(url, (0.9, "ACCEPT", "COMPLETED", ""))
        self.telemetry.record(LLMCall(
            stage="pre", provider="deepseek_api", model="deepseek-v4-flash",
            latency_ms=1, input_tokens=1000, output_tokens=6, retries=0,
            estimated_cost=0.0, status="COMPLETED",
            cache_hit_tokens=0, cache_miss_tokens=1000, url=url,
            estimated_cost_budget=self.custo_url, estimated_cost_actual=self.custo_url / 2,
        ))
        return v


class _PageClf:
    """Simula PageClassifier.classify — registra 1 LLMCall (stage=post) por
    chamada, com custo de orçamento determinístico (custo_page)."""

    def __init__(self, mapping, telemetry, custo_page):
        self.mapping = mapping
        self.telemetry = telemetry
        self.custo_page = custo_page

    def classify(self, html, url, is_pdf=False, raw_bytes=None):
        self.telemetry.record(LLMCall(
            stage="post", provider="deepseek_api", model="deepseek-v4-flash",
            latency_ms=1, input_tokens=2000, output_tokens=6, retries=0,
            estimated_cost=0.0, status="COMPLETED",
            cache_hit_tokens=0, cache_miss_tokens=2000, url=url,
            estimated_cost_budget=self.custo_page, estimated_cost_actual=self.custo_page / 2,
        ))
        return self.mapping.get(url, (None, {"status": "FAILED"}))


def _rows(output_dir):
    csvs = list(Path(output_dir).glob("decisions_*.csv"))
    assert len(csvs) == 1
    with csvs[0].open(encoding="utf-8", newline="") as f:
        return {r["url"]: r for r in csv.DictReader(f)}


def _seeds(n):
    return [(f"http://d/s{i}", None) for i in range(n)]


def _fake_dl(url, timeout_s=10.0):
    return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                          content_type="text/html", html="<html><body>x</body></html>")


def test_custo_abaixo_do_teto_processa_tudo(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)
    telemetry = TelemetryCollector()
    url_map = {u: (0.9, "REJECT", "COMPLETED", "") for u, _ in _seeds(5)}
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry, custo_url=0.1),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=False, dry_run=False,
        max_api_cost_usd=10.0, telemetry=telemetry,
    )
    result = pipe.run(_seeds(5))
    assert result["processed"] == 5
    assert result["execution"]["stop_reason"] == "queue_empty"
    assert result["execution"]["api_cost_budget_usd"] == 0.5  # 5 * 0.1


def test_custo_atinge_teto_nao_inicia_proxima_visita(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)
    telemetry = TelemetryCollector()
    url_map = {u: (0.9, "REJECT", "COMPLETED", "") for u, _ in _seeds(10)}
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry, custo_url=1.0),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=False, dry_run=False,
        max_api_cost_usd=2.5, telemetry=telemetry,
    )
    result = pipe.run(_seeds(10))
    # após visita 3, budget=3.0 >= 2.5 -> para antes da 4a visita.
    assert result["processed"] == 3
    assert result["execution"]["stop_reason"] == "max_api_cost"
    assert result["execution"]["api_cost_budget_usd"] == 3.0
    assert result["execution"]["queue_remaining"] == 7


def test_atomicidade_visita_pagina_ainda_e_processada_perto_do_limite(tmp_path, monkeypatch):
    """URL ACCEPT cujo custo sozinho já atinge o teto: a Página da MESMA
    visita ainda deve ser classificada (visita concluída por inteiro) —
    nenhuma visita PARCIAL por causa do budget."""
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)
    telemetry = TelemetryCollector()
    seeds = _seeds(2)
    url_map = {u: (0.9, "ACCEPT", "COMPLETED", "") for u, _ in seeds}
    page_map = {seeds[0][0]: ("ACCEPT", {"status": "COMPLETED", "score": 0.9})}
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry, custo_url=3.0),
        page_classifier=_PageClf(page_map, telemetry, custo_page=1.0),
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=False, dry_run=False,
        max_api_cost_usd=2.0, telemetry=telemetry,
    )
    result = pipe.run(seeds)
    rows = _rows(tmp_path)
    # a 1a visita (custo URL=3.0 já >= teto=2.0) ainda teve a Página
    # classificada — não parou no meio.
    assert rows[seeds[0][0]]["post_status"] == "COMPLETED"
    assert result["processed"] == 1
    assert result["execution"]["stop_reason"] == "max_api_cost"
    # custo final = 3.0 (URL) + 1.0 (Página) = 4.0 — inclui a Página inteira.
    assert result["execution"]["api_cost_budget_usd"] == 4.0


def test_overshoot_maximo_e_o_custo_de_exatamente_uma_visita(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)
    telemetry = TelemetryCollector()
    seeds = _seeds(3)
    url_map = {u: (0.9, "ACCEPT", "COMPLETED", "") for u, _ in seeds}
    page_map = {u: ("ACCEPT", {"status": "COMPLETED", "score": 0.9}) for u, _ in seeds}
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry, custo_url=4.0),
        page_classifier=_PageClf(page_map, telemetry, custo_page=1.0),
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=False, dry_run=False,
        max_api_cost_usd=1.0, telemetry=telemetry,
    )
    result = pipe.run(seeds)
    # budget=0 < 1.0 -> permite a 1a visita (custo=5.0: 4.0 URL + 1.0 Página);
    # depois, budget=5.0 >= 1.0 -> para. Overshoot = 5.0 - 1.0 = 4.0 =
    # exatamente o custo de UMA visita (nunca mais que isso).
    assert result["processed"] == 1
    ex = result["execution"]
    assert ex["api_cost_budget_usd"] == 5.0
    assert ex["api_cost_overshoot_usd"] == 4.0
    custo_de_uma_visita = 4.0 + 1.0
    assert ex["api_cost_overshoot_usd"] <= custo_de_uma_visita


def test_url_reject_acumula_custo_sem_chamada_de_pagina(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)
    telemetry = TelemetryCollector()
    seeds = _seeds(1)
    url_map = {seeds[0][0]: (0.1, "REJECT", "COMPLETED", "")}
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry, custo_url=0.7),
        page_classifier=_PageClf({}, telemetry, custo_page=1.0),
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=False, dry_run=False,
        max_api_cost_usd=10.0, telemetry=telemetry,
    )
    result = pipe.run(seeds)
    rows = _rows(tmp_path)
    assert rows[seeds[0][0]]["post_status"] == "NOT_RUN"    # REJECT -> nunca chama Página
    assert result["execution"]["api_cost_budget_usd"] == 0.7
    assert result["execution"]["n_calls_page"] == 0
    assert result["execution"]["n_calls_url"] == 1


def test_stop_reason_max_api_cost_preserva_shutdown_e_max_runtime(tmp_path, monkeypatch):
    """Sem max_api_cost_usd configurado (None), o critério nunca dispara —
    comportamento histórico intacto."""
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)
    telemetry = TelemetryCollector()
    seeds = _seeds(3)
    url_map = {u: (0.9, "REJECT", "COMPLETED", "") for u, _ in seeds}
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map, telemetry, custo_url=1000.0),  # custo altíssimo
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=False, dry_run=False,
        max_api_cost_usd=None, telemetry=telemetry,   # sem orçamento
    )
    result = pipe.run(seeds)
    assert result["processed"] == 3
    assert result["execution"]["stop_reason"] == "queue_empty"
    assert result["execution"]["api_cost_overshoot_usd"] is None
