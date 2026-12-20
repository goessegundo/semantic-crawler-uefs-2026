"""
Testes E2E-1 (item 1, bloqueante da E2E-0): scorer de URL e scorer de Página
independentes, cada um com seu próprio texto representativo, quando
--page-rep-file é informado — e reuso do MESMO scorer (comportamento
pré-E2E-1, usado por run_experiments.py) quando não é informado.

Usa provider="ollama" nos testes porque LLMScorer._init_ollama() não faz
nenhuma chamada de rede na construção (apenas define base_url/enabled) —
suficiente para provar a INSTANCIAÇÃO/associação de texto representativo por
estágio, sem exercitar rede real nem exigir DEEPSEEK_API_KEY.
"""

from __future__ import annotations

import argparse

import runner
from focused_crawler.scoring.llm import LLMScorer


def _base_namespace(tmp_path, **overrides) -> argparse.Namespace:
    geral = tmp_path / "representativo_google_geral.txt"
    geral.write_text("texto representativo geral", encoding="utf-8")
    base = dict(
        mode="llm", owl=None, pt_only=False, domain="Transtorno do Espectro Autista (TEA)",
        rep_file=str(geral), page_rep_file=None,
        gen_profile=False, profile_out="representativo_gerado.txt",
        llm_provider="ollama", llm_model="qwen2.5:0.5b", llm_base_url=None,
        emb_model="x", emb_threshold=0.18,
        threshold=0.24, classify_pages=True, page_threshold=0.20,
        extract=False, extract_llm=False,
        max_urls=10, expand_depth=1, save_pages=False, dry_run=False,
        expansion_policy="observe_only", max_links_per_page=0,
        language=None, enable_pdf_text=False,
        output_dir=str(tmp_path / "out"),
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_page_rep_file_ausente_reusa_o_mesmo_scorer(tmp_path):
    """Comportamento pré-E2E-1 preservado: sem --page-rep-file, URL e Página
    compartilham a MESMA instância de LLMScorer (mesmo texto representativo)."""
    a = _base_namespace(tmp_path)
    pipe = runner.build_pipeline(a)

    assert isinstance(pipe.scorer, LLMScorer)
    assert pipe.page_classifier is not None
    assert pipe.page_classifier.scorer is pipe.scorer
    assert pipe.scorer.representative_text == "texto representativo geral"


def test_page_rep_file_presente_cria_scorer_independente(tmp_path):
    """URL usa representativo_google_geral.txt; Página usa
    representativo_google_scholar.txt — dois LLMScorer distintos, mesmo
    provider/modelo, prompts/parsing/decisão inalterados (mesma classe)."""
    scholar = tmp_path / "representativo_google_scholar.txt"
    scholar.write_text("texto representativo scholar", encoding="utf-8")
    a = _base_namespace(tmp_path, page_rep_file=str(scholar))

    pipe = runner.build_pipeline(a)

    assert isinstance(pipe.scorer, LLMScorer)
    assert isinstance(pipe.page_classifier.scorer, LLMScorer)
    assert pipe.page_classifier.scorer is not pipe.scorer

    # Textos representativos corretos por estágio
    assert pipe.scorer.representative_text == "texto representativo geral"
    assert pipe.page_classifier.scorer.representative_text == "texto representativo scholar"

    # Mesmo provider/modelo nos dois estágios (não é uma nova escolha de modelo)
    assert pipe.scorer.provider == pipe.page_classifier.scorer.provider == "ollama"
    assert pipe.scorer.model_name == pipe.page_classifier.scorer.model_name == "qwen2.5:0.5b"

    # Prompts inalterados: mesma classe/métodos, não reimplementados por estágio
    assert type(pipe.scorer)._build_prompt is type(pipe.page_classifier.scorer)._build_prompt
    assert type(pipe.scorer)._build_page_prompt is type(pipe.page_classifier.scorer)._build_page_prompt
