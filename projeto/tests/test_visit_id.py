"""
Testes E2E-1B (item 4): identidade única do evento de processamento
(visit_id) e integridade dos joins entre decisions/downloads/discoveries/
llm_calls.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from focused_crawler.downloader import DownloadResult
from focused_crawler.telemetry import LLMCall, TelemetryCollector

import runner


class _URLScorer:
    def classify_url(self, url, ctx):
        return (0.9, "ACCEPT", "COMPLETED", "")


def _rows(output_dir):
    csvs = list(Path(output_dir).glob("decisions_*.csv"))
    assert len(csvs) == 1
    with csvs[0].open(encoding="utf-8", newline="") as f:
        return {r["url"]: r for r in csv.DictReader(f)}


def _jsonl(path_glob, output_dir):
    files = list(Path(output_dir).glob(path_glob))
    assert len(files) == 1
    with files[0].open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_visit_id_liga_decisions_e_downloads(tmp_path, monkeypatch):
    def fake_download(url, timeout_s=10.0):
        return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                              final_url=url, content_type="text/html",
                              html="<html><body>x</body></html>")
    monkeypatch.setattr(runner.downloader, "download", fake_download)

    pipeline = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=10, expand_depth=0, save_pages=True, dry_run=False,
    )
    pipeline.run([("http://d/a", None)])

    rows = _rows(tmp_path)
    downloads = _jsonl("downloads_*.jsonl", tmp_path)
    assert len(downloads) == 1

    decision_visit_id = rows["http://d/a"]["visit_id"]
    download_visit_id = downloads[0]["visit_id"]
    assert decision_visit_id  # não vazio
    assert decision_visit_id == download_visit_id  # join inequívoco


def test_visit_id_e_unico_por_url_dentro_do_mesmo_rid(tmp_path, monkeypatch):
    def fake_download(url, timeout_s=10.0):
        return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                              final_url=url, content_type="text/html",
                              html="<html><body>x</body></html>")
    monkeypatch.setattr(runner.downloader, "download", fake_download)

    pipeline = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=10, expand_depth=0, save_pages=False, dry_run=False,
    )
    pipeline.run([("http://d/a", None), ("http://d/b", None), ("http://d/c", None)])

    rows = _rows(tmp_path)
    visit_ids = [r["visit_id"] for r in rows.values()]
    assert len(visit_ids) == len(set(visit_ids)) == 3  # todos únicos


def test_discovering_visit_id_liga_descoberta_ao_pai(tmp_path, monkeypatch):
    html_root = ('<html><body><p>conteudo sobre TEA</p>'
                 '<a href="filho.html">filho</a></body></html>')

    def fake_download(url, timeout_s=10.0):
        if url == "http://d/root":
            return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                                  final_url=url, content_type="text/html", html=html_root)
        return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                              final_url=url, content_type="text/html",
                              html="<html><body>y</body></html>")
    monkeypatch.setattr(runner.downloader, "download", fake_download)

    pipeline = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=10, expand_depth=1, save_pages=False, dry_run=False,
        expansion_policy="observe_only",
    )
    pipeline.run([("http://d/root", None)])

    rows = _rows(tmp_path)
    discoveries = _jsonl("discoveries_*.jsonl", tmp_path)
    disco = next(d for d in discoveries if d["target_url"] == "http://d/filho.html")

    # A descoberta de filho.html foi produzida durante a visita de root —
    # discovering_visit_id deve bater com o visit_id da linha de root.
    assert disco["discovering_visit_id"] == rows["http://d/root"]["visit_id"]


def test_llm_call_carrega_url_para_join_com_llm_calls_jsonl():
    """LLMCall.url (E2E-1B, item 4) — campo aditivo, retrocompatível
    (default None). Prova que TelemetryCollector.write_jsonl persiste esse
    campo, fechando a junção llm_calls_<rid>.jsonl <-> decisions (por url)."""
    tc = TelemetryCollector()
    tc.record(LLMCall(stage="pre", provider="deepseek_api", model="deepseek-v4-flash",
                      latency_ms=100, input_tokens=10, output_tokens=2, retries=0,
                      estimated_cost=0.0001, status="COMPLETED", url="http://d/a"))
    assert tc.calls[0].url == "http://d/a"

    # Também funciona sem url (retrocompatibilidade total).
    tc.record(LLMCall(stage="pre", provider="deepseek_api", model="deepseek-v4-flash",
                      latency_ms=100, input_tokens=10, output_tokens=2, retries=0,
                      estimated_cost=0.0001, status="COMPLETED"))
    assert tc.calls[1].url is None


def test_llmscorer_propaga_url_ate_a_telemetria(monkeypatch):
    """Fim-a-fim (sem rede): LLMScorer.score()/score_page() -> _run_call ->
    _record_call -> LLMCall.url. Usa provider=ollama (sem chamada de rede na
    construção) e monkeypatcha apenas o dispatch HTTP interno, provando que a
    URL passada a score()/score_page() chega intacta até a telemetria."""
    from focused_crawler.scoring.llm import LLMScorer

    tc = TelemetryCollector()
    scorer = LLMScorer(domain="TEA", representative_text="x",
                       provider="ollama", model_name="m", telemetry=tc)
    monkeypatch.setattr(scorer, "_dispatch", lambda prompt: '{"decision":"ACCEPT"}')

    scorer.score("http://d/pre-url", anchor_text="a")
    scorer.score_page("texto da pagina", url="http://d/post-url")

    assert tc.calls[0].stage == "pre"
    assert tc.calls[0].url == "http://d/pre-url"
    assert tc.calls[1].stage == "post"
    assert tc.calls[1].url == "http://d/post-url"
