"""
Teste de regressão E2E-1 (item 4): crawl_massive.py._build_namespace() deve
sempre definir enable_pdf_text (bug da E2E-0: o namespace manualmente
construído omitia este atributo, enquanto classify_pages=True é sempre
forçado e runner.build_pipeline acessa a.enable_pdf_text incondicionalmente
nesse caminho -> AttributeError em qualquer invocação real).

Também confirma que page_rep_file e language passam a integrar o namespace
(item 1 e item 13) e que PDF continua desabilitado por padrão.
"""

from __future__ import annotations

import argparse

import crawl_massive


def _cli_namespace(**overrides) -> argparse.Namespace:
    base = dict(
        mode="llm", owl=None, domain="TEA",
        rep_file="representativo_google_geral.txt", page_rep_file=None,
        llm_provider="deepseek_api", llm_model="deepseek-v4-flash",
        emb_model="x", emb_threshold=0.18,
        threshold=0.24, page_threshold=0.20,
        expansion_policy="observe_only", max_links_per_page=15,
        max_urls=100, max_api_cost_usd=None, expand_depth=3, language=None,
        save_pages=False, no_extract=True,
        enable_pdf_text=False,
        output_dir="out",
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_build_namespace_define_enable_pdf_text():
    a = _cli_namespace()
    ns = crawl_massive._build_namespace(a)
    assert hasattr(ns, "enable_pdf_text")
    assert ns.enable_pdf_text is False  # PDF continua desabilitado por padrão


def test_build_namespace_repassa_enable_pdf_text_quando_habilitado():
    a = _cli_namespace(enable_pdf_text=True)
    ns = crawl_massive._build_namespace(a)
    assert ns.enable_pdf_text is True


def test_build_namespace_define_page_rep_file_e_language():
    a = _cli_namespace(page_rep_file="representativo_google_scholar.txt", language="pt")
    ns = crawl_massive._build_namespace(a)
    assert ns.page_rep_file == "representativo_google_scholar.txt"
    assert ns.language == "pt"


def test_build_namespace_page_rep_file_default_none():
    a = _cli_namespace()
    ns = crawl_massive._build_namespace(a)
    assert ns.page_rep_file is None
    assert ns.language is None


def test_build_namespace_integra_com_build_pipeline_dois_scorers(tmp_path):
    """Integração real: namespace produzido por crawl_massive._build_namespace()
    alimenta runner.build_pipeline() sem erro e constrói os dois scorers
    (URL=geral, Página=scholar) — fecha o ciclo entre os dois arquivos
    corrigidos na E2E-1 (não apenas construção manual de Namespace)."""
    import runner as _runner

    geral = tmp_path / "representativo_google_geral.txt"
    geral.write_text("texto geral", encoding="utf-8")
    scholar = tmp_path / "representativo_google_scholar.txt"
    scholar.write_text("texto scholar", encoding="utf-8")

    a = _cli_namespace(
        rep_file=str(geral), page_rep_file=str(scholar),
        llm_provider="ollama", llm_model="qwen2.5:0.5b",
        output_dir=str(tmp_path / "out"),
    )
    ns = crawl_massive._build_namespace(a)
    pipe = _runner.build_pipeline(ns)  # não deve levantar AttributeError

    assert pipe.scorer.representative_text == "texto geral"
    assert pipe.page_classifier.scorer.representative_text == "texto scholar"
    assert pipe.page_classifier.scorer is not pipe.scorer
    assert pipe.page_classifier.enable_pdf_text is False


def test_namespace_tem_todos_os_atributos_exigidos_por_build_pipeline():
    """runner.build_pipeline acessa estes atributos incondicionalmente (ou via
    getattr com default seguro); qualquer ausência quebraria crawl_massive.py
    em uma execução real. Lista construída por inspeção de runner.py."""
    required = {
        "mode", "owl", "pt_only", "domain", "rep_file", "gen_profile",
        "profile_out", "llm_provider", "llm_model", "llm_base_url",
        "emb_model", "emb_threshold", "threshold", "classify_pages",
        "page_threshold", "extract", "extract_llm", "max_urls", "max_api_cost_usd",
        "expand_depth", "save_pages", "dry_run", "expansion_policy",
        "max_links_per_page", "enable_pdf_text", "output_dir",
    }
    ns = crawl_massive._build_namespace(_cli_namespace())
    missing = required - set(vars(ns).keys())
    assert not missing, f"Atributos ausentes no namespace: {missing}"
