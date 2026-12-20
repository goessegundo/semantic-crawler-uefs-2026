"""
Testes das Etapas 1 e 2 — separação status × decisão e download desacoplado.

Garantem que:
  - falha do LLM devolve decision=None (nunca "N/A" nem "REJECT");
  - página vazia / falha de extração devolve None/FAILED (nunca REJECT);
  - falha técnica (pré ou download) não é convertida em REJECT;
  - o download ocorre quando o conteúdo é necessário, mesmo sem --save-pages;
  - sem necessidade de conteúdo, não há download (NOT_RUN);
  - downloads.jsonl é produzido com telemetria;
  - nenhum "N/A" é escrito como decisão.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from focused_crawler.scoring.llm import LLMScorer
from focused_crawler.scoring.page_classifier import PageClassifier
from focused_crawler.downloader import DownloadResult

import runner


# ---------------------------------------------------------------------------
# Scorers: falha ≠ REJECT
# ---------------------------------------------------------------------------

def test_llm_desabilitado_retorna_none_nao_na():
    s = LLMScorer(domain="d", representative_text="r", provider="gemini")
    s.enabled = False  # simula indisponibilidade sem tocar em rede

    dec, det = s.score("https://exemplo.org/autismo", "autismo")
    assert dec is None
    assert det["status"] == "FAILED"

    dec_p, det_p = s.score_page("algum conteúdo", "https://exemplo.org/autismo")
    assert dec_p is None
    assert det_p["status"] == "FAILED"


def test_page_classifier_texto_vazio_nao_vira_reject():
    pc = PageClassifier(scorer=object(), threshold=0.30)
    dec, det = pc.classify("<html><body></body></html>", "https://exemplo.org")
    assert dec is None
    assert det["status"] == "FAILED"
    assert det["reason"] == "empty_text"


# ---------------------------------------------------------------------------
# Runner: fakes sem rede
# ---------------------------------------------------------------------------

class _FakeURLScorer:
    """Scorer duck-typed via classify_url -> (score, decision, status, reason)."""
    def __init__(self, mapping):
        self.mapping = mapping

    def classify_url(self, url, anchor):
        v = self.mapping[url]
        return v if len(v) == 4 else (*v, "")


class _FakePageClassifier:
    def __init__(self, mapping):
        self.mapping = mapping

    def classify(self, html, url, is_pdf=False, raw_bytes=None):
        return self.mapping.get(url, (None, {"status": "FAILED"}))


def _fake_download_factory(html_ok):
    def fake_download(url, timeout_s=10.0):
        if url.endswith("/fail"):
            return DownloadResult(url=url, download_status="FAILED",
                                  error_type="Timeout", error_message="simulado")
        return DownloadResult(
            url=url, download_status="COMPLETED", http_status=200,
            content_type="text/html", content_length=len(html_ok),
            html=html_ok, html_hash="h", text_hash="t",
        )
    return fake_download


def _read_rows(output_dir: Path):
    csvs = list(Path(output_dir).glob("decisions_*.csv"))
    assert len(csvs) == 1
    with csvs[0].open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, {r["url"]: r for r in reader}


def test_runner_separa_status_de_decisao(tmp_path, monkeypatch):
    html_ok = ('<html><body><p>conteudo relevante sobre TEA</p>'
               '<a href="http://d/child">filho</a></body></html>')
    monkeypatch.setattr(runner.downloader, "download", _fake_download_factory(html_ok))

    url_scorer = _FakeURLScorer({
        "http://d/accept": (0.90, "ACCEPT", "COMPLETED"),
        "http://d/reject": (0.10, "REJECT", "COMPLETED"),
        "http://d/fail":   (0.50, "ACCEPT", "COMPLETED"),  # pré-ACCEPT, download falha
        "http://d/child":  (0.20, "REJECT", "COMPLETED"),
    })
    page_clf = _FakePageClassifier({
        "http://d/accept": ("ACCEPT", {
            "status": "COMPLETED", "score": 0.80,
            "clean_text_chars": 120, "sent_text_chars": 120,
        }),
    })

    pipeline = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path, scorer=url_scorer, page_classifier=page_clf,
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=50, expand_depth=1, save_pages=False, dry_run=False,
    )
    pipeline.run([("http://d/accept", None), ("http://d/reject", None), ("http://d/fail", None)])

    fields, rows = _read_rows(tmp_path)
    for col in ("pre_status", "pre_decision", "download_status", "post_status", "post_decision"):
        assert col in fields

    a = rows["http://d/accept"]
    assert a["pre_decision"] == "ACCEPT" and a["pre_status"] == "COMPLETED"
    assert a["download_status"] == "COMPLETED"
    assert a["post_status"] == "COMPLETED" and a["post_decision"] == "ACCEPT"
    assert a["clean_text_chars"] == "120"
    assert a["sent_text_chars"] == "120"

    r = rows["http://d/reject"]
    assert r["pre_decision"] == "REJECT"
    assert r["download_status"] == "NOT_RUN"
    assert r["post_status"] == "NOT_RUN"
    assert r["post_decision"] == ""

    frow = rows["http://d/fail"]
    assert frow["pre_decision"] == "ACCEPT"
    assert frow["download_status"] == "FAILED"
    assert frow["post_status"] == "NOT_RUN"
    assert frow["post_decision"] == ""
    assert frow["decision"] == "ACCEPT"  # compat: falha de download não vira REJECT
    # Falha técnica (download FAILED) NUNCA retém a página no corpus, mesmo
    # com pré-decisão ACCEPT: com PageClassifier ativo, retenção exige
    # post_status=COMPLETED e post_decision=ACCEPT, sem fallback para a
    # pré-decisão.
    assert frow["stored"] == "False"
    assert a["stored"] == "True"
    assert r["stored"] == "False"

    child = rows["http://d/child"]
    assert child["depth"] == "1"
    assert child["pre_decision"] == "REJECT"
    assert child["anchor_text"] == "filho"  # âncora preservada na descoberta

    for row in rows.values():
        assert "N/A" not in row.values()

    # discoveries.jsonl: evidência da descoberta do filho, com âncora
    disc = list(Path(tmp_path).glob("discoveries_*.jsonl"))
    assert len(disc) == 1
    drecs = [json.loads(l) for l in disc[0].read_text(encoding="utf-8").splitlines()]
    assert any(d["target_url"] == "http://d/child" and d["anchor_text"] == "filho"
               for d in drecs)

    # downloads.jsonl: telemetria para accept (COMPLETED) e fail (FAILED), não para reject/child
    dljsonl = list(Path(tmp_path).glob("downloads_*.jsonl"))
    assert len(dljsonl) == 1
    recs = {json.loads(l)["url"]: json.loads(l)
            for l in dljsonl[0].read_text(encoding="utf-8").splitlines()}
    assert recs["http://d/accept"]["download_status"] == "COMPLETED"
    assert recs["http://d/fail"]["download_status"] == "FAILED"
    assert "http://d/reject" not in recs
    assert "html" not in recs["http://d/accept"]  # só hashes, não o conteúdo


def test_download_desacoplado_de_save_pages(tmp_path, monkeypatch):
    """Com --save-pages OFF e expand_depth=0, a pós-classificação ainda exige
    download da página pré-ACCEPT."""
    monkeypatch.setattr(runner.downloader, "download",
                        _fake_download_factory("<html><body><p>TEA</p></body></html>"))

    pipeline = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_FakeURLScorer({"http://d/a": (0.9, "ACCEPT", "COMPLETED")}),
        page_classifier=_FakePageClassifier({"http://d/a": ("ACCEPT", {"status": "COMPLETED", "score": 0.7})}),
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=10, expand_depth=0, save_pages=False, dry_run=False,
    )
    pipeline.run([("http://d/a", None)])

    _, rows = _read_rows(tmp_path)
    assert rows["http://d/a"]["download_status"] == "COMPLETED"
    assert rows["http://d/a"]["post_status"] == "COMPLETED"


def test_sem_necessidade_de_conteudo_nao_baixa(tmp_path, monkeypatch):
    """Sem pós-classificação, sem extração, sem expansão e sem --save-pages,
    não há download."""
    def boom(url, timeout_s=10.0):
        raise AssertionError("download não deveria ocorrer")
    monkeypatch.setattr(runner.downloader, "download", boom)

    pipeline = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_FakeURLScorer({"http://d/a": (0.9, "ACCEPT", "COMPLETED")}),
        page_classifier=None,
        extractor=None, llm_extractor=None, threshold=0.0,
        max_urls=10, expand_depth=0, save_pages=False, dry_run=False,
    )
    pipeline.run([("http://d/a", None)])

    _, rows = _read_rows(tmp_path)
    assert rows["http://d/a"]["download_status"] == "NOT_RUN"
