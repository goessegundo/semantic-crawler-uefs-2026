"""
Teste da Etapa 6 — integração de telemetria no runner (custo/tempo por URL).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from focused_crawler.telemetry import TelemetryCollector, LLMCall, estimate_cost
from focused_crawler.downloader import DownloadResult
import runner


class _CostURLScorer:
    """Simula um LLM: registra uma chamada de telemetria a cada classificação."""
    def __init__(self, collector, mapping):
        self.col = collector
        self.mapping = mapping

    def classify_url(self, url, ctx):
        self.col.record(LLMCall("pre", "gemini", "m", 100, 1000, 200, 0,
                                estimate_cost("gemini", "m", 1000, 200), "COMPLETED"))
        return self.mapping.get(url, (0.0, "REJECT", "COMPLETED", ""))


def test_runner_registra_custo_e_telemetria(tmp_path, monkeypatch):
    monkeypatch.setattr(
        runner.downloader, "download",
        lambda url, timeout_s=10.0: DownloadResult(
            url=url, download_status="COMPLETED", http_status=200,
            content_type="text/html", html="<html><body><p>x</p></body></html>",
            download_ms=42),
    )

    col = TelemetryCollector()
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_CostURLScorer(col, {"http://d/a": (0.9, "ACCEPT", "COMPLETED", "")}),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=10, expand_depth=0, save_pages=True, dry_run=False,
        telemetry=col,
    )
    pipe.run([("http://d/a", None)])

    csvf = list(Path(tmp_path).glob("decisions_*.csv"))[0]
    row = list(csv.DictReader(csvf.open(encoding="utf-8")))[0]
    assert float(row["pre_cost"]) > 0            # custo atribuído à URL
    assert row["download_ms"] == "42"
    assert int(row["total_url_ms"]) >= 0

    tj = list(Path(tmp_path).glob("telemetry_*.json"))[0]
    ex = json.loads(tj.read_text(encoding="utf-8"))
    assert ex["urls_pre_classified"] == 1
    assert ex["urls_pre_accepted"] == 1
    assert ex["downloads_succeeded"] == 1
    assert ex["llm"]["n_calls"] == 1
    assert ex["llm"]["total_estimated_cost"] > 0

    assert list(Path(tmp_path).glob("llm_calls_*.jsonl"))  # log por chamada
