"""
E2E-6, item 10 — `max_urls` ilimitado (`-1`). Preserva o comportamento
histórico para valores >= 0 (incluindo max_urls=0 = zero visitas, NÃO
alterado silenciosamente) e prova que valores negativos removem o teto,
deixando queue_empty/max_runtime/max_api_cost como os critérios de parada
efetivos. Não realiza rede.
"""

from __future__ import annotations

import csv
from pathlib import Path

from focused_crawler.downloader import DownloadResult
from focused_crawler.telemetry import LLMCall, TelemetryCollector
import runner


class _URLScorer:
    def __init__(self, telemetry=None, custo_url=0.0):
        self.telemetry = telemetry
        self.custo_url = custo_url

    def classify_url(self, url, ctx):
        if self.telemetry is not None:
            self.telemetry.record(LLMCall(
                stage="pre", provider="deepseek_api", model="deepseek-v4-flash",
                latency_ms=1, input_tokens=100, output_tokens=6, retries=0,
                estimated_cost=0.0, status="COMPLETED",
                cache_hit_tokens=0, cache_miss_tokens=100, url=url,
                estimated_cost_budget=self.custo_url, estimated_cost_actual=self.custo_url,
            ))
        return (0.9, "REJECT", "COMPLETED", "")


def _rows(output_dir):
    csvs = list(Path(output_dir).glob("decisions_*.csv"))
    assert len(csvs) == 1
    with csvs[0].open(encoding="utf-8", newline="") as f:
        return {r["url"]: r for r in csv.DictReader(f)}


def _seeds(n):
    return [(f"http://d/s{i}", None) for i in range(n)]


def _fake_dl(url, timeout_s=10.0):
    return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                          content_type="text/html", html="<html></html>")


def _run(tmp_path, monkeypatch, *, max_urls, n_seeds=5, **kw):
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(kw.get("telemetry"), kw.get("custo_url", 0.0)),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=max_urls, expand_depth=0, save_pages=False, dry_run=False,
        **{k: v for k, v in kw.items() if k not in ("custo_url",)},
    )
    return pipe.run(_seeds(n_seeds))


def test_max_urls_positivo_preserva_historico(tmp_path, monkeypatch):
    result = _run(tmp_path, monkeypatch, max_urls=3, n_seeds=5)
    assert result["processed"] == 3
    assert result["execution"]["stop_reason"] == "max_urls"


def test_max_urls_zero_preserva_zero_visitas(tmp_path, monkeypatch):
    result = _run(tmp_path, monkeypatch, max_urls=0, n_seeds=5)
    assert result["processed"] == 0


def test_max_urls_negativo_permite_processar_toda_a_fila(tmp_path, monkeypatch):
    result = _run(tmp_path, monkeypatch, max_urls=-1, n_seeds=37)
    assert result["processed"] == 37
    assert result["execution"]["stop_reason"] == "queue_empty"
    # jamais reclassificado como "max_urls" quando o teto está desativado.
    assert "max_urls" != result["execution"]["stop_reason"]


def test_max_urls_negativo_max_api_cost_continua_interrompendo(tmp_path, monkeypatch):
    telemetry = TelemetryCollector()
    result = _run(tmp_path, monkeypatch, max_urls=-1, n_seeds=10,
                  telemetry=telemetry, custo_url=1.0, max_api_cost_usd=3.5)
    assert result["processed"] == 4   # apos 3 visitas budget=3.0<3.5 -> permite a 4a; apos ela budget=4.0>=3.5 -> para
    assert result["execution"]["stop_reason"] == "max_api_cost"


def test_max_urls_negativo_queue_empty_continua_interrompendo(tmp_path, monkeypatch):
    result = _run(tmp_path, monkeypatch, max_urls=-1, n_seeds=4)
    assert result["processed"] == 4
    assert result["execution"]["stop_reason"] == "queue_empty"
    assert result["execution"]["queue_remaining"] == 0


def test_max_urls_negativo_max_runtime_continua_interrompendo(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download", _fake_dl)
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=-1, expand_depth=0, save_pages=False, dry_run=False,
        max_runtime_s=0.0000001,
    )
    import time
    time.sleep(0.01)
    result = pipe.run(_seeds(50))
    assert result["execution"]["stop_reason"] == "max_runtime"
    assert result["processed"] < 50
