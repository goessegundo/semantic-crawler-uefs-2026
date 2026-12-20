"""
Teste de regressão — `max_links_per_page=0` (revisão E2E-5, pré-execução
definitiva). Confirma que `0` já é o modo ilimitado histórico
(`runner.py`: `cap = max_links_per_page if max_links_per_page > 0 else
len(link_records)`), sem necessidade de alteração de código. Não realiza
rede.
"""

from __future__ import annotations

import csv
from pathlib import Path

from focused_crawler.downloader import DownloadResult
import runner


class _URLScorer:
    def classify_url(self, url, ctx):
        return (0.9, "ACCEPT", "COMPLETED", "")


def _rows(output_dir):
    csvs = list(Path(output_dir).glob("decisions_*.csv"))
    assert len(csvs) == 1
    with csvs[0].open(encoding="utf-8", newline="") as f:
        return {r["url"]: r for r in csv.DictReader(f)}


def _run_hub(monkeypatch, tmp_path, *, max_links_per_page, n_children=20):
    html = ("<html><body>"
            + "".join(f'<a href="http://d/c{i}">c{i}</a>' for i in range(n_children))
            + "</body></html>")

    def fake_dl(url, timeout_s=10.0):
        h = html if url == "http://d/hub" else "<html></html>"
        return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                              content_type="text/html", html=h)
    monkeypatch.setattr(runner.downloader, "download", fake_dl)

    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=50, expand_depth=1, save_pages=False, dry_run=False,
        expansion_policy="observe_only", max_links_per_page=max_links_per_page,
    )
    pipe.run([("http://d/hub", None)])
    return _rows(tmp_path)


def test_max_links_per_page_0_e_ilimitado(tmp_path, monkeypatch):
    rows = _run_hub(monkeypatch, tmp_path, max_links_per_page=0, n_children=20)
    children = [u for u in rows if u.startswith("http://d/c")]
    assert len(children) == 20      # nenhum corte aplicado


def test_max_links_per_page_15_ainda_trunca(tmp_path, monkeypatch):
    rows = _run_hub(monkeypatch, tmp_path, max_links_per_page=15, n_children=20)
    children = [u for u in rows if u.startswith("http://d/c")]
    assert len(children) == 15      # comportamento histórico preservado


def test_max_links_per_page_negativo_tambem_e_ilimitado(tmp_path, monkeypatch):
    rows = _run_hub(monkeypatch, tmp_path, max_links_per_page=-1, n_children=20)
    children = [u for u in rows if u.startswith("http://d/c")]
    assert len(children) == 20      # só '> 0' ativa o corte; <=0 é ilimitado
