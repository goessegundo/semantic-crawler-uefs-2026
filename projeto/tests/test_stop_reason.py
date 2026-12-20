"""
Testes E2E-3A: correção do stop_reason em runner.py — achado real do piloto
E2E (manifest registrou "queue_empty" com queue_remaining=260, porque a
parada por orçamento de URLs nunca era rotulada corretamente; o código só
sabia dizer "shutdown"/"max_runtime" via break, e o valor default
"queue_empty" nunca era corrigido quando o loop terminava naturalmente por
processed>=max_urls com a fila ainda não vazia).

Cobre exatamente os quatro casos exigidos:
  frontier vazia            -> "queue_empty"
  processed >= max_urls     -> "max_urls"
  max_runtime excedido      -> "max_runtime"
  shutdown solicitado       -> "shutdown"
"""

from __future__ import annotations

from focused_crawler.downloader import DownloadResult

import runner


class _URLScorer:
    def classify_url(self, url, ctx):
        return (0.9, "ACCEPT", "COMPLETED", "")


def _dl_ok(url, timeout_s=10.0):
    return DownloadResult(url=url, download_status="COMPLETED", http_status=200,
                          final_url=url, content_type="text/html",
                          html="<html><body>x</body></html>")


def test_stop_reason_queue_empty_quando_fila_esvazia_naturalmente(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download", _dl_ok)
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=100, expand_depth=0, save_pages=False, dry_run=False,
    )
    r = pipe.run([("http://d/a", None), ("http://d/b", None)])
    assert r["execution"]["stop_reason"] == "queue_empty"
    assert r["execution"]["queue_remaining"] == 0


def test_stop_reason_max_urls_quando_orcamento_atingido_com_fila_nao_vazia(tmp_path, monkeypatch):
    """Reproduz exatamente o achado do piloto: max_urls menor que o número
    de seeds/descobertas disponíveis -> fila ainda tem itens ao final."""
    monkeypatch.setattr(runner.downloader, "download", _dl_ok)
    seeds = [(f"http://d/{i}", None) for i in range(5)]
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=3, expand_depth=0, save_pages=False, dry_run=False,
    )
    r = pipe.run(seeds)
    assert r["execution"]["stop_reason"] == "max_urls"  # CRÍTICO: era "queue_empty" antes da correção
    assert r["execution"]["queue_remaining"] == 2
    assert r["execution"]["urls_pre_classified"] == 3


def test_stop_reason_max_runtime_preservado(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download", _dl_ok)
    seeds = [(f"http://d/{i}", None) for i in range(5)]
    # max_runtime_s extremamente pequeno -> dispara na primeira verificação
    # do loop, antes mesmo da primeira URL ser processada.
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=100, expand_depth=0, save_pages=False, dry_run=False,
        max_runtime_s=-1.0,  # já "excedido" desde o início
    )
    r = pipe.run(seeds)
    assert r["execution"]["stop_reason"] == "max_runtime"
    assert r["execution"]["queue_remaining"] == 5


def test_stop_reason_shutdown_preservado(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.downloader, "download", _dl_ok)
    seeds = [(f"http://d/{i}", None) for i in range(5)]
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=100, expand_depth=0, save_pages=False, dry_run=False,
        shutdown_check=lambda: True,  # sempre pede parada
    )
    r = pipe.run(seeds)
    assert r["execution"]["stop_reason"] == "shutdown"
    assert r["execution"]["queue_remaining"] == 5


def test_stop_reason_max_urls_exatamente_quando_fila_tambem_esvazia(tmp_path, monkeypatch):
    """Caso-limite: max_urls é atingido exatamente quando a fila também
    esvazia (nenhuma URL sobra). Deve prevalecer 'queue_empty' (mais
    fundamental), não 'max_urls' — ambíguo, mas fila vazia é o caso comum
    do dia a dia e não deve virar 'max_urls' só porque o número bateu."""
    monkeypatch.setattr(runner.downloader, "download", _dl_ok)
    seeds = [(f"http://d/{i}", None) for i in range(3)]
    pipe = runner.CrawlerPipeline(
        mode="llm", output_dir=tmp_path,
        scorer=_URLScorer(), page_classifier=None, extractor=None, llm_extractor=None,
        threshold=0.0, max_urls=3, expand_depth=0, save_pages=False, dry_run=False,
    )
    r = pipe.run(seeds)
    assert r["execution"]["stop_reason"] == "queue_empty"
    assert r["execution"]["queue_remaining"] == 0
