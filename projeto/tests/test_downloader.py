"""
Testes da Etapa 2 — download com telemetria (focused_crawler.downloader).

Garantem que falhas técnicas (HTTP 4xx, timeout, conteúdo não textual) são
registradas como download_status=FAILED/COMPLETED com metadados, sem virar REJECT.
"""

from __future__ import annotations

import requests

from focused_crawler import downloader


class _FakeResp:
    def __init__(self, status_code=200, url="http://x", headers=None,
                 content=b"", text="", apparent_encoding="utf-8"):
        self.status_code = status_code
        self.url = url
        self.headers = headers or {}
        self.content = content
        self._text = text
        self.encoding = None
        self.apparent_encoding = apparent_encoding

    @property
    def text(self):
        return self._text


def test_download_sucesso(monkeypatch):
    monkeypatch.setattr(
        downloader.requests, "get",
        lambda url, **kw: _FakeResp(200, url=url,
                                    headers={"Content-Type": "text/html"},
                                    content=b"<html>ok autismo</html>"),
    )
    dl = downloader.download("http://exemplo.org/a")
    assert dl.download_status == "COMPLETED"
    assert dl.http_status == 200
    assert "autismo" in dl.html
    assert dl.content_type == "text/html"
    assert dl.html_hash and dl.text_hash
    assert dl.download_attempted is True


def test_download_http_404_nao_e_reject(monkeypatch):
    monkeypatch.setattr(
        downloader.requests, "get",
        lambda url, **kw: _FakeResp(404, url=url,
                                    headers={"Content-Type": "text/html"},
                                    content=b"not found"),
    )
    dl = downloader.download("http://exemplo.org/404")
    assert dl.download_status == "FAILED"
    assert dl.http_status == 404
    assert dl.error_type == "HTTP404"
    assert dl.html == ""


def test_download_timeout(monkeypatch):
    def raise_timeout(url, **kw):
        raise requests.exceptions.Timeout("estourou")
    monkeypatch.setattr(downloader.requests, "get", raise_timeout)

    dl = downloader.download("http://exemplo.org/lento")
    assert dl.download_status == "FAILED"
    assert dl.error_type == "download_timeout"
    assert dl.download_attempted is True
    assert dl.html == ""


def test_download_conteudo_nao_textual(monkeypatch):
    monkeypatch.setattr(
        downloader.requests, "get",
        lambda url, **kw: _FakeResp(200, url=url,
                                    headers={"Content-Type": "application/pdf"},
                                    content=b"%PDF-1.7 binario"),
    )
    dl = downloader.download("http://exemplo.org/doc.pdf")
    assert dl.download_status == "COMPLETED"  # download ok
    assert dl.html == ""                       # sem texto (não vira REJECT)
    assert dl.content_type == "application/pdf"
    assert dl.html_hash  # bytes presentes


def test_to_record_omite_conteudo():
    dl = downloader.DownloadResult(url="http://x", html="conteudo grande")
    rec = dl.to_record()
    assert "html" not in rec
    assert rec["url"] == "http://x"
