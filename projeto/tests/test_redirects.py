"""
Testes de tratamento de redirecionamento (orientação de 2026-07-11, item 4).

Garantem que:
  - original_url é preservada e final_url registra a URL efetivamente servida;
  - a coluna redirected reflete corretamente se houve redirecionamento;
  - links relativos da página são resolvidos contra final_url (não a URL
    original pré-redirect) — bug corrigido nesta sessão;
  - o conteúdo classificado é o da resposta final (já era o caso: dl.html vem
    de r.content após requests seguir os redirects).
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
        v = self.mapping.get(url, (0.0, "REJECT", "COMPLETED"))
        return v if len(v) == 4 else (*v, "")


class _PageClf:
    def __init__(self, mapping):
        self.mapping = mapping

    def classify(self, html, url, is_pdf=False, raw_bytes=None):
        return self.mapping.get(url, (None, {"status": "FAILED"}))


def _rows(output_dir):
    csvs = list(Path(output_dir).glob("decisions_*.csv"))
    assert len(csvs) == 1
    with csvs[0].open(encoding="utf-8", newline="") as f:
        return {r["url"]: r for r in csv.DictReader(f)}


def test_original_url_final_url_e_redirected(tmp_path, monkeypatch):
    """http://d/old redireciona para http://d/new/section — original_url
    preservada, final_url registrada, redirected=True."""
    html = '<html><body><p>conteudo sobre TEA</p><a href="child.html">c</a></body></html>'

    def fake_download(url, timeout_s=10.0):
        return DownloadResult(
            url=url, download_status="COMPLETED", http_status=200,
            final_url="http://d/new/section/", content_type="text/html", html=html,
        )
    monkeypatch.setattr(runner.downloader, "download", fake_download)

    pipeline = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer({"http://d/old": (0.9, "ACCEPT", "COMPLETED")}),
        page_classifier=_PageClf({
            "http://d/old": ("ACCEPT", {"status": "COMPLETED", "score": 0.8}),
        }),
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=1, save_pages=False, dry_run=False,
        expansion_policy="observe_only",
    )
    pipeline.run([("http://d/old", None)])

    rows = _rows(tmp_path)
    row = rows["http://d/old"]
    assert row["original_url"] == "http://d/old"
    assert row["final_url"] == "http://d/new/section/"
    assert row["redirected"] == "True"

    # link relativo "child.html" deve resolver contra final_url (base nova),
    # não contra a URL original pré-redirect
    assert "http://d/new/section/child.html" in rows


def test_sem_redirect_redirected_false(tmp_path, monkeypatch):
    html = "<html><body><p>conteudo sobre TEA</p></body></html>"

    def fake_download(url, timeout_s=10.0):
        return DownloadResult(
            url=url, download_status="COMPLETED", http_status=200,
            final_url=url, content_type="text/html", html=html,
        )
    monkeypatch.setattr(runner.downloader, "download", fake_download)

    pipeline = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer({"http://d/a": (0.9, "ACCEPT", "COMPLETED")}),
        page_classifier=_PageClf({"http://d/a": ("ACCEPT", {"status": "COMPLETED", "score": 0.8})}),
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=10, expand_depth=0, save_pages=False, dry_run=False,
    )
    pipeline.run([("http://d/a", None)])

    row = _rows(tmp_path)["http://d/a"]
    assert row["original_url"] == "http://d/a"
    assert row["final_url"] == "http://d/a"
    assert row["redirected"] == "False"


def test_redirect_chain_preservado_no_download_record(monkeypatch):
    """DownloadResult.redirect_chain guarda os saltos intermediários; nunca
    aparece em to_record() como bytes/objeto não serializável (já é list[str])."""
    import requests
    import focused_crawler.downloader as dlmod

    class _FakeHistResp:
        def __init__(self, url):
            self.url = url

    class _FakeResp:
        status_code = 200
        url = "http://d/final"
        headers = {"Content-Type": "text/html"}
        content = b"<html><body>x</body></html>"
        history = [_FakeHistResp("http://d/a"), _FakeHistResp("http://d/b")]
        encoding = "utf-8"
        text = "<html><body>x</body></html>"

    monkeypatch.setattr(requests, "get", lambda *a, **k: _FakeResp())
    dl = dlmod.download("http://d/a")

    assert dl.redirect_chain == ["http://d/a", "http://d/b"]
    rec = dl.to_record()
    assert rec["redirect_chain"] == ["http://d/a", "http://d/b"]
    assert "raw_bytes" not in rec
