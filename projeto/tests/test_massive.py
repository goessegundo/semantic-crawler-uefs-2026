"""
Testes dos ganchos opt-in da coleta prolongada no CrawlerPipeline:
rate limiting, robots.txt, checkpoint e resume. (default off → controlado intacto)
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
        return self.mapping.get(url, (0.9, "ACCEPT", "COMPLETED", ""))


def _dl_ok(url, timeout_s=10.0):
    return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                          content_type="text/html",
                          html="<html><body><p>conteudo</p></body></html>")


def _rows(output_dir):
    f = list(Path(output_dir).glob("decisions_*.csv"))[0]
    with open(f, encoding="utf-8", newline="") as fh:
        return {r["url"]: r for r in csv.DictReader(fh)}


def test_rate_limit_e_robots(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download", _dl_ok)
    waited = []

    class _RL:
        def wait(self, url):
            waited.append(url)

    class _Robots:
        def allowed(self, url):
            return "blocked" not in url

    ckpt = tmp_path / "ck.json"
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer({}), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=10, expand_depth=0, save_pages=True, dry_run=False,
        rate_limiter=_RL(), robots=_Robots(),
        checkpoint_path=str(ckpt), checkpoint_every=1,
    )
    pipe.run([("http://d/ok", None), ("http://d/blocked", None)])

    rows = _rows(tmp_path)
    assert rows["http://d/ok"]["download_status"] == "COMPLETED"
    assert rows["http://d/blocked"]["download_status"] == "SKIPPED_ROBOTS"
    assert "http://d/ok" in waited            # rate limiter chamado
    assert "http://d/blocked" not in waited    # robots barra antes do rate limit
    assert ckpt.exists()                       # checkpoint gravado


def test_checkpoint_e_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download", _dl_ok)
    ckpt = tmp_path / "ck.json"
    seeds = [("http://d/a", None), ("http://d/b", None), ("http://d/c", None)]

    # Run 1 — encerra após 2 URLs (shutdown), deixando 1 na fila.
    state = {"n": 0}

    def sd():
        state["n"] += 1
        return state["n"] > 2

    pipe1 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer({}), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=10, expand_depth=0, save_pages=True, dry_run=False,
        checkpoint_path=str(ckpt), shutdown_check=sd,
    )
    r1 = pipe1.run(seeds)
    assert r1["execution"]["stop_reason"] == "shutdown"
    assert r1["execution"]["queue_remaining"] == 1

    # Run 2 — resume: retoma a fila e conclui.
    pipe2 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer({}), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=10, expand_depth=0, save_pages=True, dry_run=False,
        checkpoint_path=str(ckpt), resume=True,
    )
    r2 = pipe2.run(seeds)
    assert r2["execution"]["stop_reason"] == "queue_empty"

    rows = _rows(tmp_path)
    assert set(rows) == {"http://d/a", "http://d/b", "http://d/c"}   # 3 únicas, sem duplicar
