"""
Testes E2E-1 (item 7): schema e corretude do manifest de proveniência
produzido para execuções via crawl_massive.py (focused_crawler/manifest.py).

Não faz nenhuma chamada de rede nem instancia scorers — testa apenas a
montagem do dicionário/escrita do arquivo a partir de valores conhecidos.
"""

from __future__ import annotations

import hashlib
import json

from focused_crawler import manifest as _manifest


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_build_crawl_manifest_hashes_dos_textos_representativos(tmp_path):
    seeds = tmp_path / "seeds.txt"
    seeds.write_text("http://a\nhttp://b\n", encoding="utf-8", newline="")
    geral = tmp_path / "representativo_google_geral.txt"
    geral.write_text("texto geral", encoding="utf-8", newline="")
    scholar = tmp_path / "representativo_google_scholar.txt"
    scholar.write_text("texto scholar", encoding="utf-8", newline="")

    man = _manifest.build_crawl_manifest(
        run_id="RID123", entrypoint="crawl_massive.py", cli_args={"mode": "llm"},
        seeds_path=str(seeds),
        url_provider="deepseek_api", url_model="deepseek-v4-flash", url_rep_file=str(geral),
        page_provider="deepseek_api", page_model="deepseek-v4-flash", page_rep_file=str(scholar),
        expansion_policy="observe_only", pdf_enabled=False, language_filter=None,
        max_urls=100000, expand_depth=3, max_links_per_page=15, max_runtime_min=0.0,
        http_timeout_s=10.0, llm_timeout_s=600, http_retries=0, llm_retries_note="x",
        per_domain_delay_s=1.0, global_delay_s=0.0,
        robots_enabled=False, robots_block_on_error=False,
        output_dir=str(tmp_path / "out"), started_at="2026-08-23T00:00:00",
    )

    assert man["run_id"] == "RID123"
    assert man["url_classifier"]["representative_text"]["hash"]["sha256"] == _sha256("texto geral")
    assert man["page_classifier"]["representative_text"]["hash"]["sha256"] == _sha256("texto scholar")
    assert man["page_classifier"]["shares_scorer_with_url"] is False
    assert man["seeds"]["hash"]["sha256"] == _sha256("http://a\nhttp://b\n")
    assert man["pdf_enabled"] is False
    # E2E-1B, item 5: code snapshot substitui scoring_llm_module_sha256.
    assert man["code"]["code_snapshot_sha256"]
    llm_entry = next(f for f in man["code"]["code_files"]
                     if f["path"] == "focused_crawler/scoring/llm.py")
    assert llm_entry["sha256"] is not None


def test_page_classifier_ausente_quando_page_rep_file_nao_informado(tmp_path):
    seeds = tmp_path / "seeds.txt"
    seeds.write_text("http://a\n", encoding="utf-8")
    geral = tmp_path / "rep.txt"
    geral.write_text("x", encoding="utf-8")

    man = _manifest.build_crawl_manifest(
        run_id="RID2", entrypoint="crawl_massive.py", cli_args={},
        seeds_path=str(seeds),
        url_provider="deepseek_api", url_model="deepseek-v4-flash", url_rep_file=str(geral),
        page_provider=None, page_model=None, page_rep_file=None,
        expansion_policy="observe_only", pdf_enabled=False, language_filter=None,
        max_urls=10, expand_depth=0, max_links_per_page=0, max_runtime_min=0.0,
        http_timeout_s=10.0, llm_timeout_s=600, http_retries=0, llm_retries_note="x",
        per_domain_delay_s=0.0, global_delay_s=0.0,
        robots_enabled=False, robots_block_on_error=False,
        output_dir=str(tmp_path / "out"), started_at="2026-08-23T00:00:00",
    )
    assert man["page_classifier"]["shares_scorer_with_url"] is True
    assert man["page_classifier"]["representative_text"] is None


def test_manifest_arquivo_inexistente_nao_levanta_excecao(tmp_path):
    man = _manifest.build_crawl_manifest(
        run_id="RID3", entrypoint="crawl_massive.py", cli_args={},
        seeds_path=str(tmp_path / "nao_existe.txt"),
        url_provider="deepseek_api", url_model="deepseek-v4-flash",
        url_rep_file=str(tmp_path / "tambem_nao_existe.txt"),
        page_provider=None, page_model=None, page_rep_file=None,
        expansion_policy="observe_only", pdf_enabled=False, language_filter=None,
        max_urls=10, expand_depth=0, max_links_per_page=0, max_runtime_min=0.0,
        http_timeout_s=10.0, llm_timeout_s=600, http_retries=0, llm_retries_note="x",
        per_domain_delay_s=0.0, global_delay_s=0.0,
        robots_enabled=False, robots_block_on_error=False,
        output_dir=str(tmp_path / "out"), started_at="2026-08-23T00:00:00",
    )
    assert man["seeds"]["hash"]["error"] == "arquivo_nao_encontrado"


def test_write_manifest_grava_json_valido(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    man = {"run_id": "RID4", "x": 1}
    path = _manifest.write_manifest(out, "RID4", man)
    assert path.name == "manifest_RID4.json"
    assert json.loads(path.read_text(encoding="utf-8")) == man


def test_write_manifest_e_atomico_sem_deixar_tmp_orfao(tmp_path):
    """E2E-1B, item 3: escrita via arquivo .tmp + replace — não deve sobrar
    arquivo temporário após a escrita, e uma leitura concorrente nunca vê
    conteúdo parcial (replace() é atômico no mesmo filesystem)."""
    out = tmp_path / "out"
    path = _manifest.write_manifest(out, "RID5", {"status": "RUNNING"})
    assert path.exists()
    assert not path.with_suffix(path.suffix + ".tmp").exists()

    # Reescreve (transição de estado RUNNING -> COMPLETED) — mesma garantia.
    path2 = _manifest.write_manifest(out, "RID5", {"status": "COMPLETED"})
    assert path2 == path
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "COMPLETED"
    assert not path.with_suffix(path.suffix + ".tmp").exists()


def test_code_snapshot_inclui_modulos_do_pipeline_e_e_deterministico(tmp_path):
    seeds = tmp_path / "seeds.txt"
    seeds.write_text("http://a\n", encoding="utf-8", newline="")
    geral = tmp_path / "rep.txt"
    geral.write_text("x", encoding="utf-8", newline="")

    kwargs = dict(
        entrypoint="crawl_massive.py", cli_args={},
        seeds_path=str(seeds),
        url_provider="deepseek_api", url_model="deepseek-v4-flash", url_rep_file=str(geral),
        page_provider=None, page_model=None, page_rep_file=None,
        expansion_policy="observe_only", pdf_enabled=False, language_filter=None,
        max_urls=10, expand_depth=0, max_links_per_page=0, max_runtime_min=0.0,
        http_timeout_s=10.0, llm_timeout_s=600, http_retries=0, llm_retries_note="x",
        per_domain_delay_s=0.0, global_delay_s=0.0,
        robots_enabled=False, robots_block_on_error=False,
        output_dir=str(tmp_path / "out"), started_at="2026-08-23T00:00:00",
    )
    man1 = _manifest.build_crawl_manifest(run_id="A", **kwargs)
    man2 = _manifest.build_crawl_manifest(run_id="B", **kwargs)  # run_id não afeta o código

    paths = {f["path"] for f in man1["code"]["code_files"]}
    for expected in ("runner.py", "crawl_massive.py",
                     "focused_crawler/scoring/llm.py",
                     "focused_crawler/scoring/page_classifier.py",
                     "focused_crawler/downloader.py",
                     "focused_crawler/discovery.py",
                     "focused_crawler/checkpoint.py",
                     "focused_crawler/politeness.py",
                     "focused_crawler/telemetry.py",
                     "focused_crawler/manifest.py"):
        assert expected in paths

    # Determinístico: mesmo código no disco -> mesmo hash agregado,
    # independente de run_id ou de qualquer outro parâmetro variável.
    assert man1["code"]["code_snapshot_sha256"] == man2["code"]["code_snapshot_sha256"]


def test_manifest_sem_max_api_cost_usd_cost_budget_policy_e_none(tmp_path):
    seeds = tmp_path / "seeds.txt"
    seeds.write_text("http://a\n", encoding="utf-8", newline="")
    geral = tmp_path / "rep.txt"
    geral.write_text("x", encoding="utf-8", newline="")

    man = _manifest.build_crawl_manifest(
        run_id="RID6", entrypoint="crawl_massive.py", cli_args={},
        seeds_path=str(seeds),
        url_provider="deepseek_api", url_model="deepseek-v4-flash", url_rep_file=str(geral),
        page_provider=None, page_model=None, page_rep_file=None,
        expansion_policy="observe_only", pdf_enabled=False, language_filter=None,
        max_urls=10, expand_depth=0, max_links_per_page=0, max_runtime_min=0.0,
        http_timeout_s=10.0, llm_timeout_s=600, http_retries=0, llm_retries_note="x",
        per_domain_delay_s=0.0, global_delay_s=0.0,
        robots_enabled=False, robots_block_on_error=False,
        output_dir=str(tmp_path / "out"), started_at="2026-08-23T00:00:00",
    )
    assert man["limits"]["max_api_cost_usd"] is None
    assert man["cost_budget_policy"] is None


def test_manifest_com_max_api_cost_usd_registra_politica_e_tarifas(tmp_path):
    seeds = tmp_path / "seeds.txt"
    seeds.write_text("http://a\n", encoding="utf-8", newline="")
    geral = tmp_path / "rep.txt"
    geral.write_text("x", encoding="utf-8", newline="")

    man = _manifest.build_crawl_manifest(
        run_id="RID7", entrypoint="crawl_massive.py", cli_args={},
        seeds_path=str(seeds),
        url_provider="deepseek_api", url_model="deepseek-v4-flash", url_rep_file=str(geral),
        page_provider="deepseek_api", page_model="deepseek-v4-flash", page_rep_file=str(geral),
        expansion_policy="hard", pdf_enabled=False, language_filter=None,
        max_urls=-1, expand_depth=-1, max_links_per_page=0, max_runtime_min=2880.0,
        max_api_cost_usd=10.0,
        http_timeout_s=10.0, llm_timeout_s=600, http_retries=0, llm_retries_note="x",
        per_domain_delay_s=1.0, global_delay_s=0.0,
        robots_enabled=True, robots_block_on_error=False,
        output_dir=str(tmp_path / "out"), started_at="2026-08-23T00:00:00",
    )
    assert man["limits"]["max_api_cost_usd"] == 10.0
    policy = man["cost_budget_policy"]
    assert policy is not None
    assert policy["max_api_cost_usd"] == 10.0
    assert policy["budget_accumulator_uses"] == "peak"
    assert policy["stop_reason"] == "max_api_cost"
    assert policy["rates_usd_per_million_tokens"]["peak"]["cache_miss"] == 0.44
    assert policy["rates_usd_per_million_tokens"]["off_peak"]["cache_miss"] == 0.22
    assert policy["rates_ref_date"] == "2026-08-24"


def test_sanitize_exception_redige_api_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-super-secreta-123456")
    exc = RuntimeError("Auth failed for key sk-super-secreta-123456 on request")
    out = _manifest.sanitize_exception(exc)
    assert out["type"] == "RuntimeError"
    assert "sk-super-secreta-123456" not in out["message"]
    assert "REDACTED" in out["message"]


def test_sanitize_exception_trunca_mensagens_longas():
    exc = RuntimeError("x" * 2000)
    out = _manifest.sanitize_exception(exc, max_len=100)
    assert len(out["message"]) <= 100
