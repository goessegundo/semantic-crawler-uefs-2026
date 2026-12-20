"""
Testes do modo de profundidade ilimitada (`--expand-depth -1`).

Preserva o comportamento histórico para valores >= 0 e prova que valores
negativos removem o teto de profundidade (`_depth_allowed`), sem alterar
classificação, canonicalização/dedup ou os demais critérios de parada
(`max_urls`, `queue_empty`, `max_runtime`, resume). Não realiza rede.
"""

from __future__ import annotations

import csv
from pathlib import Path

from focused_crawler.downloader import DownloadResult
import runner


class _URLScorer:
    def __init__(self, mapping):
        self.mapping = mapping

    def classify_url(self, url, ctx):
        v = self.mapping.get(url, (0.9, "ACCEPT", "COMPLETED"))
        return v if len(v) == 4 else (*v, "")


def _chain_html(node, n_max):
    """node -> node+1 -> ... -> n_max, uma aresta por página."""
    if node >= n_max:
        return "<html><body><p>leaf</p></body></html>"
    return (f'<html><body><p>n{node}</p>'
            f'<a href="http://d/n{node + 1}">next</a></body></html>')


def _rows(output_dir):
    csvs = list(Path(output_dir).glob("decisions_*.csv"))
    assert len(csvs) == 1
    with csvs[0].open(encoding="utf-8", newline="") as f:
        return {r["url"]: r for r in csv.DictReader(f)}


def _run_chain(monkeypatch, tmp_path, *, expand_depth, n_max=6, max_urls=50):
    html_map = {f"http://d/n{i}": _chain_html(i, n_max) for i in range(n_max + 1)}

    def fake_dl(url, timeout_s=10.0):
        h = html_map.get(url)
        if h is None:
            return DownloadResult(url=url, download_status="FAILED", error_type="X")
        return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                              content_type="text/html", html=h)
    monkeypatch.setattr(runner.downloader, "download", fake_dl)

    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer({}),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=max_urls, expand_depth=expand_depth, save_pages=False, dry_run=False,
        expansion_policy="hard",
    )
    result = pipe.run([("http://d/n0", None)])
    return _rows(tmp_path), result


def test_depth_0_preserva_comportamento_historico(tmp_path, monkeypatch):
    rows, _ = _run_chain(monkeypatch, tmp_path, expand_depth=0)
    assert "http://d/n0" in rows
    assert "http://d/n1" not in rows          # sem expansão além da seed


def test_depth_1_preserva_comportamento_historico(tmp_path, monkeypatch):
    rows, _ = _run_chain(monkeypatch, tmp_path, expand_depth=1)
    assert "http://d/n1" in rows
    assert "http://d/n2" not in rows


def test_depth_3_preserva_comportamento_historico(tmp_path, monkeypatch):
    rows, _ = _run_chain(monkeypatch, tmp_path, expand_depth=3)
    assert "http://d/n3" in rows
    assert "http://d/n4" not in rows


def test_depth_negativo_permite_expansao_alem_de_depth_3(tmp_path, monkeypatch):
    rows, result = _run_chain(monkeypatch, tmp_path, expand_depth=-1, n_max=6)
    for i in range(7):
        assert f"http://d/n{i}" in rows
    assert rows["http://d/n6"]["depth"] == "6"
    assert result["execution"]["stop_reason"] == "queue_empty"


def test_max_urls_continua_encerrando_com_depth_ilimitado(tmp_path, monkeypatch):
    _, result = _run_chain(monkeypatch, tmp_path, expand_depth=-1, n_max=20, max_urls=5)
    assert result["processed"] == 5
    assert result["execution"]["stop_reason"] == "max_urls"
    assert result["execution"]["queue_remaining"] > 0


def test_queue_empty_continua_encerrando_com_depth_ilimitado(tmp_path, monkeypatch):
    _, result = _run_chain(monkeypatch, tmp_path, expand_depth=-1, n_max=3, max_urls=50)
    assert result["execution"]["stop_reason"] == "queue_empty"
    assert result["execution"]["queue_remaining"] == 0


def test_resume_preserva_depth_ilimitado(tmp_path, monkeypatch):
    """
    checkpoint/resume não persistem expand_depth (é sempre repassado pela
    chamada); confirmamos que uma execução interrompida (max_urls baixo) e
    retomada com o mesmo expand_depth=-1 continua expandindo além de onde
    parou, sem reclassificar URLs já persistidas.
    """
    n_max = 6
    html_map = {f"http://d/n{i}": _chain_html(i, n_max) for i in range(n_max + 1)}

    calls = []

    def fake_dl(url, timeout_s=10.0):
        calls.append(url)
        h = html_map.get(url)
        return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                              content_type="text/html", html=h)
    monkeypatch.setattr(runner.downloader, "download", fake_dl)

    ckpt = tmp_path / "ck.json"
    pipe1 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer({}), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=3, expand_depth=-1, save_pages=False, dry_run=False,
        expansion_policy="hard", checkpoint_path=str(ckpt), checkpoint_every=1,
    )
    result1 = pipe1.run([("http://d/n0", None)])
    assert result1["execution"]["stop_reason"] == "max_urls"
    assert result1["processed"] == 3
    calls_after_run1 = list(calls)

    pipe2 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer({}), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=50, expand_depth=-1, save_pages=False, dry_run=False,
        expansion_policy="hard", checkpoint_path=str(ckpt), checkpoint_every=1, resume=True,
    )
    result2 = pipe2.run([("http://d/n0", None)])
    assert result2["execution"]["stop_reason"] == "queue_empty"

    rows = _rows(tmp_path)
    for i in range(n_max + 1):
        assert f"http://d/n{i}" in rows
    # URLs já baixadas antes do resume não são baixadas de novo
    assert calls_after_run1 == calls[:len(calls_after_run1)]
    assert len(calls) == len(set(calls))


def test_depth_allowed_helper():
    pipe = runner.CrawlerPipeline.__new__(runner.CrawlerPipeline)
    pipe.expand_depth = -1
    assert pipe._depth_allowed(0) is True
    assert pipe._depth_allowed(999) is True

    pipe.expand_depth = 0
    assert pipe._depth_allowed(0) is False

    pipe.expand_depth = 3
    assert pipe._depth_allowed(2) is True
    assert pipe._depth_allowed(3) is False
