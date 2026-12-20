"""
Testes da Etapa 5 — políticas de expansão (hard/observe_only/tunnel) e retenção.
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


def _run(monkeypatch, tmp_path, *, policy, expand_depth, url_map, page_map, html_map,
         page_classifier=True, seed="http://d/hub"):
    def fake_dl(url, timeout_s=10.0):
        h = html_map.get(url)
        if h is None:
            return DownloadResult(url=url, download_status="FAILED", error_type="X")
        return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                              content_type="text/html", html=h)
    monkeypatch.setattr(runner.downloader, "download", fake_dl)

    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map),
        page_classifier=_PageClf(page_map) if page_classifier else None,
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=expand_depth, save_pages=False, dry_run=False,
        expansion_policy=policy,
    )
    pipe.run([(seed, None)])
    return _rows(tmp_path)


_HUB_HTML = '<html><body><p>hub</p><a href="http://d/child">c</a></body></html>'
_CHILD_HTML = '<html><body><p>child</p><a href="http://d/grand">g</a></body></html>'


def test_observe_only_expande_pos_reject(tmp_path, monkeypatch):
    rows = _run(
        monkeypatch, tmp_path, policy="observe_only", expand_depth=1,
        url_map={"http://d/hub": (0.9, "ACCEPT", "COMPLETED"),
                 "http://d/child": (0.9, "ACCEPT", "COMPLETED")},
        page_map={"http://d/hub": ("REJECT", {"status": "COMPLETED", "score": 0.1})},
        html_map={"http://d/hub": _HUB_HTML},
    )
    # hub pós-REJECT ainda expande; filho descoberto
    assert "http://d/child" in rows
    assert rows["http://d/hub"]["expanded"] == "True"
    assert rows["http://d/hub"]["stored"] == "False"     # pós-REJECT não é retido


def test_hard_nao_expande_pos_reject(tmp_path, monkeypatch):
    rows = _run(
        monkeypatch, tmp_path, policy="hard", expand_depth=1,
        url_map={"http://d/hub": (0.9, "ACCEPT", "COMPLETED")},
        page_map={"http://d/hub": ("REJECT", {"status": "COMPLETED", "score": 0.1})},
        html_map={"http://d/hub": _HUB_HTML},
    )
    assert "http://d/child" not in rows          # hard não expande pós-REJECT
    assert rows["http://d/hub"]["expanded"] == "False"


def test_tunnel_limita_pos_reject_consecutivo(tmp_path, monkeypatch):
    rows = _run(
        monkeypatch, tmp_path, policy="tunnel", expand_depth=2,
        url_map={"http://d/hub": (0.9, "ACCEPT", "COMPLETED"),
                 "http://d/child": (0.9, "ACCEPT", "COMPLETED"),
                 "http://d/grand": (0.9, "ACCEPT", "COMPLETED")},
        page_map={"http://d/hub": ("REJECT", {"status": "COMPLETED", "score": 0.1}),
                  "http://d/child": ("REJECT", {"status": "COMPLETED", "score": 0.1})},
        html_map={"http://d/hub": _HUB_HTML, "http://d/child": _CHILD_HTML},
    )
    # hub (nível 0) faz tunnel → child; child (nível 1, pós-REJECT) NÃO faz outro tunnel
    assert "http://d/child" in rows
    assert rows["http://d/child"]["discovered_via_tunnel"] == "True"
    assert rows["http://d/child"]["tunnel_level"] == "1"
    assert "http://d/grand" not in rows          # no máximo 1 pós-REJECT consecutivo


def test_max_links_per_page_limita_e_diversifica(tmp_path, monkeypatch):
    html_multi = ("<html><body>"
                  + "".join(f'<a href="http://d/c{i}">c{i}</a>' for i in range(5))
                  + "</body></html>")

    def fake_dl(url, timeout_s=10.0):
        h = html_multi if url == "http://d/hub" else "<html></html>"
        return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                              content_type="text/html", html=h)
    monkeypatch.setattr(runner.downloader, "download", fake_dl)

    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer({"http://d/hub": (0.9, "ACCEPT", "COMPLETED")}),
        page_classifier=None, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=1, save_pages=False, dry_run=False,
        expansion_policy="observe_only", max_links_per_page=2,
    )
    pipe.run([("http://d/hub", None)])
    rows = _rows(tmp_path)
    children = [u for u in rows if u.startswith("http://d/c")]
    assert len(children) == 2      # 5 links no hub, mas só 2 enfileirados


def test_filtro_idioma_exclui_en(tmp_path, monkeypatch):
    html = ('<html><body><p>x</p><a href="http://d/child">c</a></body></html>')
    monkeypatch.setattr(runner.downloader, "download",
                        lambda url, timeout_s=10.0: DownloadResult(
                            url=url, download_status="COMPLETED", http_status=200,
                            content_type="text/html", html=html))

    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer({"http://d/en": (0.9, "ACCEPT", "COMPLETED"),
                           "http://d/pt": (0.9, "ACCEPT", "COMPLETED")}),
        page_classifier=_PageClf({
            "http://d/en": ("ACCEPT", {"status": "COMPLETED", "score": 0.9, "language": "en"}),
            "http://d/pt": ("ACCEPT", {"status": "COMPLETED", "score": 0.9, "language": "pt"}),
        }),
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=1, save_pages=False, dry_run=False,
        expansion_policy="observe_only", target_language="pt",
    )
    pipe.run([("http://d/en", None), ("http://d/pt", None)])
    rows = _rows(tmp_path)

    # EN: fora de escopo → não retido, não expandido
    assert rows["http://d/en"]["in_scope"] == "False"
    assert rows["http://d/en"]["stored"] == "False"
    assert rows["http://d/en"]["expanded"] == "False"
    # PT: em escopo → retido e expandido
    assert rows["http://d/pt"]["in_scope"] == "True"
    assert rows["http://d/pt"]["stored"] == "True"
    assert rows["http://d/pt"]["expanded"] == "True"
    # child descoberto só a partir da página PT (a EN não expandiu)
    assert "http://d/child" in rows


def test_retencao_por_pos_decisao(tmp_path, monkeypatch):
    rows = _run(
        monkeypatch, tmp_path, policy="observe_only", expand_depth=0,
        url_map={"http://d/hub": (0.9, "ACCEPT", "COMPLETED")},
        page_map={"http://d/hub": ("ACCEPT", {"status": "COMPLETED", "score": 0.9})},
        html_map={"http://d/hub": _HUB_HTML},
    )
    assert rows["http://d/hub"]["stored"] == "True"      # pós-ACCEPT → retido


def test_retencao_sem_classificador_usa_pre(tmp_path, monkeypatch):
    rows = _run(
        monkeypatch, tmp_path, policy="observe_only", expand_depth=0,
        url_map={"http://d/hub": (0.9, "ACCEPT", "COMPLETED")},
        page_map={},
        html_map={"http://d/hub": _HUB_HTML},
        page_classifier=False,
    )
    # sem pós-classificação, retenção cai para a pré-decisão (ACCEPT)
    assert rows["http://d/hub"]["stored"] == "True"
