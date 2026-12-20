"""
E2E-6-hardening, item 8/10 — `--save-pages` (snapshot de HTML bruto) como
evidência de aquisição. Política corrigida: salva toda página baixada com
SUCESSO e efetivamente analisada pelo classificador de Página, independente
de ACCEPT/REJECT (antes: só páginas retidas/ACCEPT — mismatch identificado
na auditoria). Cobre: geração para ACCEPT e REJECT, correspondência de
snapshot_path, não sobrescrita entre visitas, rastreabilidade de redirect,
resume sem corrupção/sobrescrita (saved_idx reconciliado dos arquivos reais,
não do checkpoint defasado), ausência de impacto na decisão e ausência de
chamada LLM adicional. Não realiza rede.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from focused_crawler.downloader import DownloadResult
import runner


class _URLScorer:
    def __init__(self, mapping):
        self.mapping = mapping

    def classify_url(self, url, ctx):
        return self.mapping.get(url, (0.9, "ACCEPT", "COMPLETED", ""))


class _PageClf:
    def __init__(self, mapping):
        self.mapping = mapping
        self.n_calls = 0

    def classify(self, html, url, is_pdf=False, raw_bytes=None):
        self.n_calls += 1
        return self.mapping.get(url, ("REJECT", {"status": "COMPLETED", "score": 0.1}))


def _rows(output_dir):
    csvs = list(Path(output_dir).glob("decisions_*.csv"))
    assert len(csvs) == 1
    with csvs[0].open(encoding="utf-8", newline="") as f:
        return {r["url"]: r for r in csv.DictReader(f)}


def _pages_dir(output_dir):
    dirs = list(Path(output_dir).glob("pages_*"))
    assert len(dirs) == 1
    return dirs[0]


def _fake_dl(final_urls=None):
    final_urls = final_urls or {}
    def _dl(url, timeout_s=10.0):
        return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                              final_url=final_urls.get(url, url),
                              content_type="text/html", html=f"<html><body>{url}</body></html>")
    return _dl


def test_snapshot_gerado_para_accept_e_reject(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download", _fake_dl())
    seeds = [("http://d/a", None), ("http://d/b", None)]
    url_map = {u: (0.9, "ACCEPT", "COMPLETED", "") for u, _ in seeds}
    page_map = {"http://d/a": ("ACCEPT", {"status": "COMPLETED", "score": 0.9}),
                "http://d/b": ("REJECT", {"status": "COMPLETED", "score": 0.1})}
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map), page_classifier=_PageClf(page_map),
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=True, dry_run=False,
    )
    pipe.run(seeds)
    rows = _rows(tmp_path)
    assert rows["http://d/a"]["stored"] == "True"
    assert rows["http://d/b"]["stored"] == "False"     # REJECT -> não retida no corpus
    # mas AMBAS geraram snapshot (baixadas com sucesso e analisadas).
    assert rows["http://d/a"]["html_path"] != ""
    assert rows["http://d/b"]["html_path"] != ""
    pdir = _pages_dir(tmp_path)
    assert len(list(pdir.glob("page_*.html"))) == 2


def test_snapshot_path_corresponde_ao_arquivo_real_e_conteudo_integral(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download", _fake_dl())
    seeds = [("http://d/a", None)]
    url_map = {"http://d/a": (0.9, "ACCEPT", "COMPLETED", "")}
    page_map = {"http://d/a": ("ACCEPT", {"status": "COMPLETED", "score": 0.9})}
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map), page_classifier=_PageClf(page_map),
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=True, dry_run=False,
    )
    pipe.run(seeds)
    rows = _rows(tmp_path)
    fpath = Path(rows["http://d/a"]["html_path"])
    assert fpath.exists()
    assert fpath.read_text(encoding="utf-8") == "<html><body>http://d/a</body></html>"

    # downloads.jsonl também referencia o mesmo caminho (snapshot_path).
    downloads_path = list(Path(tmp_path).glob("downloads_*.jsonl"))[0]
    with downloads_path.open(encoding="utf-8") as f:
        drec = json.loads(f.readline())
    assert drec["snapshot_path"] == str(fpath)


def test_duas_visitas_nao_sobrescrevem_snapshots(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download", _fake_dl())
    seeds = [("http://d/a", None), ("http://d/b", None), ("http://d/c", None)]
    url_map = {u: (0.9, "ACCEPT", "COMPLETED", "") for u, _ in seeds}
    page_map = {u: ("REJECT", {"status": "COMPLETED", "score": 0.1}) for u, _ in seeds}
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map), page_classifier=_PageClf(page_map),
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=True, dry_run=False,
    )
    pipe.run(seeds)
    rows = _rows(tmp_path)
    paths = {rows[u]["html_path"] for u, _ in seeds}
    assert len(paths) == 3   # 3 arquivos distintos, nenhuma colisão
    for u, _ in seeds:
        content = Path(rows[u]["html_path"]).read_text(encoding="utf-8")
        assert content == f"<html><body>{u}</body></html>"   # conteúdo correto, não misturado


def test_redirect_mantem_rastreabilidade_do_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download",
                        _fake_dl(final_urls={"http://d/old": "http://d/new"}))
    seeds = [("http://d/old", None)]
    url_map = {"http://d/old": (0.9, "ACCEPT", "COMPLETED", "")}
    page_map = {"http://d/old": ("ACCEPT", {"status": "COMPLETED", "score": 0.9})}
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map), page_classifier=_PageClf(page_map),
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=True, dry_run=False,
    )
    pipe.run(seeds)
    rows = _rows(tmp_path)
    row = rows["http://d/old"]
    assert row["redirected"] == "True"
    assert row["final_url"] == "http://d/new"
    assert row["html_path"] != ""
    assert Path(row["html_path"]).exists()


def test_habilitar_snapshot_nao_altera_decisao_url_ou_pagina(tmp_path, monkeypatch):
    """Mesmo cenário rodado com save_pages=False e save_pages=True produz
    exatamente as mesmas decisões (pre_decision/post_decision/stored)."""
    seeds = [("http://d/a", None), ("http://d/b", None)]
    url_map = {u: (0.9, "ACCEPT", "COMPLETED", "") for u, _ in seeds}
    page_map = {"http://d/a": ("ACCEPT", {"status": "COMPLETED", "score": 0.9}),
                "http://d/b": ("REJECT", {"status": "COMPLETED", "score": 0.1})}

    resultados = {}
    for save in (False, True):
        out = tmp_path / f"out_{save}"
        monkeypatch.setattr(runner.downloader, "download", _fake_dl())
        pipe = runner.CrawlerPipeline(
            mode="llm", output_dir=out,
            scorer=_URLScorer(url_map), page_classifier=_PageClf(page_map),
            extractor=None, llm_extractor=None, threshold=0.0,
            max_urls=50, expand_depth=0, save_pages=save, dry_run=False,
        )
        pipe.run(seeds)
        resultados[save] = _rows(out)

    for u, _ in seeds:
        r_false = resultados[False][u]
        r_true = resultados[True][u]
        for campo in ("pre_decision", "post_decision", "stored", "post_status", "pre_status"):
            assert r_false[campo] == r_true[campo], f"{campo} divergiu para {u}"


def test_habilitar_snapshot_nao_adiciona_chamada_llm(tmp_path, monkeypatch):
    """O contador de chamadas do PageClassifier de teste é idêntico com
    save_pages ligado/desligado — salvar HTML é I/O local, não LLM."""
    seeds = [("http://d/a", None)]
    url_map = {"http://d/a": (0.9, "ACCEPT", "COMPLETED", "")}
    page_map = {"http://d/a": ("ACCEPT", {"status": "COMPLETED", "score": 0.9})}

    monkeypatch.setattr(runner.downloader, "download", _fake_dl())
    clf_false = _PageClf(page_map)
    pipe_false = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path / "f", scorer=_URLScorer(url_map),
        page_classifier=clf_false, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=False, dry_run=False,
    )
    pipe_false.run(seeds)

    clf_true = _PageClf(page_map)
    pipe_true = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path / "t", scorer=_URLScorer(url_map),
        page_classifier=clf_true, extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=0, save_pages=True, dry_run=False,
    )
    pipe_true.run(seeds)

    assert clf_false.n_calls == clf_true.n_calls == 1


def test_read_saved_idx_reconstroi_do_disco():
    """Unidade: _read_saved_idx ignora o checkpoint e lê os arquivos reais."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        pdir = Path(d)
        (pdir / "page_0001.html").write_text("x", encoding="utf-8")
        (pdir / "page_0002.html").write_text("x", encoding="utf-8")
        (pdir / "page_0007.html").write_text("x", encoding="utf-8")
        assert runner._read_saved_idx(pdir) == 7

    assert runner._read_saved_idx(None) == 0


def test_resume_reconcilia_saved_idx_a_partir_dos_arquivos_reais(tmp_path, monkeypatch):
    """Simula checkpoint DEFASADO (saved_idx menor que os arquivos
    realmente salvos em disco, cenário real observado na execução
    interrompida) -> resume NÃO deve reaproveitar índices já usados, o que
    sobrescreveria snapshots existentes com conteúdo de outra URL. Usa uma
    página hub com um link, de forma que uma URL nova seja descoberta e
    permaneça na fronteira quando max_urls interrompe pipe1 — o resume então
    processa essa URL naturalmente (sem precisar re-semear)."""
    hub_html = '<html><body>hub<a href="http://d/child">c</a></body></html>'

    def dl(url, timeout_s=10.0):
        h = hub_html if url == "http://d/hub" else f"<html><body>{url}</body></html>"
        return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                              content_type="text/html", html=h)
    monkeypatch.setattr(runner.downloader, "download", dl)

    ckpt = tmp_path / "ck.json"
    url_map = {"http://d/hub": (0.9, "ACCEPT", "COMPLETED", ""),
               "http://d/child": (0.9, "ACCEPT", "COMPLETED", "")}
    page_map = {"http://d/hub": ("ACCEPT", {"status": "COMPLETED", "score": 0.9}),
                "http://d/child": ("ACCEPT", {"status": "COMPLETED", "score": 0.9})}

    pipe1 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map), page_classifier=_PageClf(page_map),
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=1, expand_depth=1, save_pages=True, dry_run=False,
        expansion_policy="hard",
        checkpoint_path=str(ckpt), checkpoint_every=1,
    )
    pipe1.run([("http://d/hub", None)])   # só o hub processado; child fica na fila

    rows1 = _rows(tmp_path)
    hub_saved_path = rows1["http://d/hub"]["html_path"]
    assert hub_saved_path != ""

    # Corrompe o checkpoint para simular defasagem (saved_idx real=1, salvo=0).
    snap = json.loads(ckpt.read_text(encoding="utf-8"))
    snap["saved_idx"] = 0
    ckpt.write_text(json.dumps(snap), encoding="utf-8")

    pipe2 = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(url_map), page_classifier=_PageClf(page_map),
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=1, save_pages=True, dry_run=False,
        expansion_policy="hard",
        checkpoint_path=str(ckpt), checkpoint_every=1, resume=True,
    )
    pipe2.run([("http://d/hub", None)])

    # o snapshot do hub NÃO foi sobrescrito (checkpoint corrompido dizia
    # saved_idx=0, o que faria o child reusar o índice 1 do hub sem a
    # reconciliação a partir do disco).
    assert Path(hub_saved_path).read_text(encoding="utf-8") == "<html><body>hub<a href=\"http://d/child\">c</a></body></html>"

    rows2 = _rows(tmp_path)
    child_path = Path(rows2["http://d/child"]["html_path"])
    hub_idx = int(Path(hub_saved_path).stem.split("_", 1)[1])
    child_idx = int(child_path.stem.split("_", 1)[1])
    assert child_idx != hub_idx
    assert child_path.read_text(encoding="utf-8") == "<html><body>http://d/child</body></html>"
