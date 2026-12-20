"""
Testes do harness de classificação unificada do pool (classify_pool_content.py)
— etapa 2 do experimento controlado (orientação de 2026-07-10/11).

Sem rede: downloader.download é monkeypatchado. Cobre:
  - download único por URL, compartilhado entre abordagens;
  - PENDENTE (download FAILED) nunca vira REJECT, replicado igual em cada abordagem;
  - manifest.json no mesmo formato usado por run_experiments.py (compat evaluate_runs.py);
  - nenhuma expansão de fronteira (não há discoveries.jsonl nem descoberta de URL nova).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import classify_pool_content as cpc
from focused_crawler.downloader import DownloadResult


class _FakeScorer:
    """Scorer duck-typed via classify_page(text, url) -> (decision, score, status)."""
    def __init__(self, decision="ACCEPT", score=0.7, status="COMPLETED"):
        self.decision = decision
        self.score = score
        self.status = status
        self.calls = []

    def classify_page(self, text, url):
        self.calls.append(url)
        return self.decision, self.score, self.status


def _write_pool_csv(tmp_path, urls):
    path = tmp_path / "pool_urls.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["url", "onto", "any_accept"])
        for u in urls:
            w.writerow([u, "ACCEPT", "SIM"])
    return path


def test_load_pool_urls_dedup_preserva_ordem(tmp_path):
    path = _write_pool_csv(tmp_path, ["http://a", "http://b", "http://a"])
    urls = cpc.load_pool_urls(str(path))
    assert urls == ["http://a", "http://b"]


def test_download_pool_once_baixa_cada_url_uma_vez(tmp_path, monkeypatch):
    calls = []

    def fake_download(url, timeout_s=10.0):
        calls.append(url)
        return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                              content_type="text/html", html="<html><body><p>x</p></body></html>")

    monkeypatch.setattr(cpc.downloader, "download", fake_download)
    urls = ["http://a", "http://b"]
    results = cpc.download_pool_once(urls, tmp_path)

    assert calls == urls                      # uma chamada de download por URL, nesta ordem
    assert set(results.keys()) == set(urls)
    assert (tmp_path / "downloads_pool.jsonl").exists()


def test_classify_approach_over_pool_pendente_download_falho_nao_vira_reject(tmp_path):
    downloads = {
        "http://ok":   DownloadResult(url="http://ok", download_status="COMPLETED",
                                       html="<html><body><p>" + ("conteudo sobre TEA " * 30) + "</p></body></html>"),
        "http://fail": DownloadResult(url="http://fail", download_status="FAILED", error_type="HTTP404"),
    }
    scorer = _FakeScorer("ACCEPT", 0.6)
    info = cpc.classify_approach_over_pool(
        "onto", "ontology", scorer, 0.3, ["http://ok", "http://fail"], downloads,
        tmp_path, "TEA", "exp-run-1",
    )
    rows = list(csv.DictReader(open(info["decisions_csv"], encoding="utf-8")))
    by_url = {r["url"]: r for r in rows}

    assert by_url["http://ok"]["post_decision"] == "ACCEPT"
    assert by_url["http://ok"]["stored"] == "True"

    assert by_url["http://fail"]["post_status"] == "NOT_RUN"
    assert by_url["http://fail"]["post_decision"] == ""     # nunca REJECT
    assert by_url["http://fail"]["stored"] == "False"
    assert by_url["http://fail"]["download_status"] == "FAILED"
    assert by_url["http://fail"]["download_reason"] == "HTTP404"

    assert scorer.calls == ["http://ok"]                     # scorer nunca chamado p/ falha de download


def test_mesmo_download_compartilhado_entre_duas_abordagens(tmp_path):
    """As duas abordagens recebem o MESMO texto (mesmo download), sem re-baixar."""
    html = "<html><body><p>" + ("conteudo sobre TEA e autismo " * 30) + "</p></body></html>"
    downloads = {"http://x": DownloadResult(url="http://x", download_status="COMPLETED", html=html)}

    scorer_a = _FakeScorer("ACCEPT", 0.9)
    scorer_b = _FakeScorer("REJECT", 0.1)

    info_a = cpc.classify_approach_over_pool(
        "approach_a", "ontology", scorer_a, 0.3, ["http://x"], downloads, tmp_path, "TEA", "run1")
    info_b = cpc.classify_approach_over_pool(
        "approach_b", "ontology", scorer_b, 0.3, ["http://x"], downloads, tmp_path, "TEA", "run1")

    row_a = list(csv.DictReader(open(info_a["decisions_csv"], encoding="utf-8")))[0]
    row_b = list(csv.DictReader(open(info_b["decisions_csv"], encoding="utf-8")))[0]

    # mesma quantidade de texto enviada para as duas abordagens (mesmo download)
    assert row_a["clean_text_chars"] == row_b["clean_text_chars"]
    assert row_a["sent_text_chars"] == row_b["sent_text_chars"]
    # decisões podem divergir (scorers diferentes) — o que importa é a ENTRADA idêntica
    assert row_a["post_decision"] == "ACCEPT"
    assert row_b["post_decision"] == "REJECT"


def test_classify_approach_over_pool_nao_gera_discoveries():
    """O harness do pool não expande fronteira — não deve existir lógica de descoberta."""
    assert not hasattr(cpc, "extract_link_records")
    import inspect
    src = inspect.getsource(cpc)
    assert "discoveries" not in src.lower()


def test_manifest_schema_compativel_com_evaluate_runs(tmp_path, monkeypatch):
    """manifest.json produzido tem o mesmo formato {"approaches": {chave: {"decisions_csv":...}}}
    usado por run_experiments.py, de modo que evaluate_runs.py funciona sem alteração."""
    def fake_download(url, timeout_s=10.0):
        return DownloadResult(url=url, download_status="COMPLETED",
                              html="<html><body><p>" + ("TEA autismo " * 40) + "</p></body></html>")
    monkeypatch.setattr(cpc.downloader, "download", fake_download)

    pool_csv = _write_pool_csv(tmp_path, ["http://a"])

    urls = cpc.load_pool_urls(str(pool_csv))
    downloads = cpc.download_pool_once(urls, tmp_path / "out")
    scorer = _FakeScorer("ACCEPT", 0.6)
    info = cpc.classify_approach_over_pool(
        "onto", "ontology", scorer, 0.3, urls, downloads, tmp_path / "out", "TEA", "run1")

    manifest = {"approaches": {"onto": info}}
    manifest_path = tmp_path / "out" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "onto" in loaded["approaches"]
    assert Path(loaded["approaches"]["onto"]["decisions_csv"]).exists()

    # evaluate_runs.load_decisions_from_csv precisa achar coluna 'url' e 'decision'
    from evaluate_runs import load_decisions_from_csv
    data = load_decisions_from_csv(loaded["approaches"]["onto"]["decisions_csv"])
    assert "http://a" in data
    assert data["http://a"]["decision"] == "ACCEPT"
