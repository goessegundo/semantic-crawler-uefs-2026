"""
Testes E2E-1 (item 6 e item 8): instrumentação pura de canonical_url,
parent_url, canonical_final_url, final_url_duplicate e timestamp_iso.

Confirma que os novos campos são registrados corretamente e que NENHUM deles
altera dedup/queue/expansão/retenção — apenas dois seeds redirecionando para
o MESMO destino final continuam sendo processados como dois eventos
distintos (a decisão sobre qual unidade contar no orçamento/HR/IR fica
pendente para E2E-2, conforme instruído).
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


def _rows(output_dir):
    csvs = list(Path(output_dir).glob("decisions_*.csv"))
    assert len(csvs) == 1
    with csvs[0].open(encoding="utf-8", newline="") as f:
        return {r["url"]: r for r in csv.DictReader(f)}


def test_canonical_url_e_timestamp_registrados(tmp_path, monkeypatch):
    """Seeds/links já são canonicalizados ANTES de entrar na fila (runner.py:
    canonicalize() no seed loop; discovery.extract_link_records() nos links
    descobertos) — por isso "url" na fila já é a forma canônica, e
    canonical_url == url em toda linha. A coluna existe para tornar essa
    forma canônica EXPLÍCITA (E2E-0 apontou sua ausência como lacuna),
    eliminando a necessidade de o consumidor do CSV conhecer/reimplementar
    canonicalize() para confirmar isso."""
    def fake_download(url, timeout_s=10.0):
        return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                              final_url=url, content_type="text/html",
                              html="<html><body>x</body></html>")
    monkeypatch.setattr(runner.downloader, "download", fake_download)

    pipeline = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer({}), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=10, expand_depth=0, save_pages=True, dry_run=False,
    )
    # Seed com esquema/host maiúsculos + fragmento: canonicalize() lowercasa
    # apenas scheme/host (não o path) e remove o fragmento.
    pipeline.run([("HTTP://D/a#frag", None)])

    rows = _rows(tmp_path)
    row = rows["http://d/a"]
    assert row["canonical_url"] == row["url"] == "http://d/a"
    assert row["timestamp_iso"]  # não vazio, formato ISO-like


def test_duas_urls_redirecionando_para_o_mesmo_destino_sao_processadas_e_marcadas(
    tmp_path, monkeypatch
):
    """A e B redirecionam para C. Ambas continuam sendo baixadas/classificadas
    separadamente (dedup por URL original inalterada) — mas a 2a a chegar em C
    fica marcada com final_url_duplicate=True, permitindo identificar o caso
    sem mudar contagem de max_urls/orçamento (decisão pendente p/ E2E-2)."""
    def fake_download(url, timeout_s=10.0):
        return DownloadResult(
            url=url, download_status="COMPLETED", http_status=200,
            final_url="http://d/c", content_type="text/html",
            html="<html><body>conteudo</body></html>",
        )
    monkeypatch.setattr(runner.downloader, "download", fake_download)

    pipeline = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer({}), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=10, expand_depth=0, save_pages=True, dry_run=False,
    )
    pipeline.run([("http://d/a", None), ("http://d/b", None)])

    rows = _rows(tmp_path)
    assert set(rows) == {"http://d/a", "http://d/b"}  # dedup por URL original: nenhuma perdida

    for r in rows.values():
        assert r["canonical_final_url"] == "http://d/c"
    duplicates = [r["final_url_duplicate"] for r in rows.values()]
    assert duplicates.count("True") == 1   # a segunda a chegar
    assert duplicates.count("False") == 1  # a primeira a chegar


def test_parent_url_registrado_para_link_descoberto(tmp_path, monkeypatch):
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
        scorer=_URLScorer({}), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=10, expand_depth=1, save_pages=False, dry_run=False,
        expansion_policy="observe_only",
    )
    pipeline.run([("http://d/root", None)])

    rows = _rows(tmp_path)
    assert rows["http://d/root"]["parent_url"] == ""  # seed: sem origem
    assert rows["http://d/filho.html"]["parent_url"] == "http://d/root"
