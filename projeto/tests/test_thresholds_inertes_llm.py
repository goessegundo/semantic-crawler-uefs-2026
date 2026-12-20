"""
E2E-6-hardening — auditoria de --threshold/--emb-threshold/--page-threshold
no caminho --mode llm + DeepSeek. Confirma que são inertes (não afetam
nenhuma decisão ACCEPT/REJEITA) e portanto podem ser omitidos do comando
definitivo — as flags continuam existindo no CLI (usadas por --mode
ontology/embedding), só não fazem parte do comando desta dissertação para
--mode llm. Não realiza rede.
"""

from __future__ import annotations

import argparse

import runner


def _cli_namespace(**overrides) -> argparse.Namespace:
    base = dict(
        mode="llm", owl=None, pt_only=False, domain="TEA",
        rep_file="representativo_google_geral.txt", page_rep_file=None,
        gen_profile=False, profile_out="representativo_gerado.txt",
        llm_provider="ollama", llm_model="qwen2.5:0.5b", llm_base_url=None,
        emb_model="x", emb_threshold=0.30,
        threshold=0.28, classify_pages=True, page_threshold=0.20,
        extract=False, extract_llm=False,
        max_urls=10, expand_depth=0, save_pages=False, dry_run=False,
        expansion_policy="hard", max_links_per_page=0, language=None,
        enable_pdf_text=False, output_dir="out",
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_page_classifier_llm_isinstance_ignora_threshold_na_decisao():
    """PageClassifier._score_page, para scorer LLMScorer, nunca compara
    contra self.threshold (a decisão vem inteiramente de scorer.score_page).
    Confirma por inspeção do código-fonte do método (a decisão real só pode
    ser verificada fim-a-fim com uma chamada real, fora de escopo aqui —
    mas a AUSÊNCIA de comparação com threshold é uma propriedade estática do
    código, verificável diretamente)."""
    import inspect
    from focused_crawler.scoring.page_classifier import PageClassifier
    src = inspect.getsource(PageClassifier._score_page)
    # Isola o ramo `isinstance(scorer, LLMScorer)` do restante do método
    # (que legitimamente usa self.threshold para ontology/embedding).
    idx = src.index("isinstance(scorer, LLMScorer)")
    llm_branch = src[idx:]
    assert "self.threshold" not in llm_branch


def test_pre_classificacao_llm_bypassa_self_threshold_via_classify_url():
    """CrawlerPipeline._score_url usa hasattr(scorer, 'classify_url') como
    seam — LLMScorer expõe classify_url, então o ramo que usa self.threshold
    (só alcançável para GraphOntologyScorer, sem esse método) nunca executa
    para --mode llm. Confirma por inspeção do código-fonte."""
    import inspect
    src = inspect.getsource(runner.CrawlerPipeline._score_url)
    idx = src.index('hasattr(scorer, "classify_url")')
    before_bypass = src[:idx]
    after_bypass = src[idx:]
    assert "return scorer.classify_url(url, ctx)" in after_bypass
    # o uso de self.threshold só aparece DEPOIS do bypass (ramo ontology).
    assert "self.threshold" not in before_bypass


def test_build_pipeline_llm_ignora_emb_threshold(tmp_path, monkeypatch):
    """--emb-threshold só é lido dentro do ramo mode=='embedding' de
    build_pipeline — para mode=='llm', o valor é irrelevante. Prova
    construindo dois pipelines com emb_threshold muito diferentes e
    confirmando que ambos resultam no mesmo LLMScorer/threshold irrelevante
    (a própria construção não falha nem diverge)."""
    geral = tmp_path / "representativo_google_geral.txt"
    geral.write_text("texto geral", encoding="utf-8")

    a1 = _cli_namespace(rep_file=str(geral), emb_threshold=0.0, output_dir=str(tmp_path / "o1"))
    a2 = _cli_namespace(rep_file=str(geral), emb_threshold=0.99, output_dir=str(tmp_path / "o2"))
    pipe1 = runner.build_pipeline(a1)
    pipe2 = runner.build_pipeline(a2)
    assert type(pipe1.scorer).__name__ == "LLMScorer"
    assert type(pipe2.scorer).__name__ == "LLMScorer"
    # nenhum atributo de threshold do scorer LLM depende de emb_threshold.
    assert not hasattr(pipe1.scorer, "threshold")


def test_build_pipeline_llm_page_threshold_so_afeta_campo_informativo(tmp_path):
    """--page-threshold é sempre repassado ao PageClassifier construído
    (mesmo em --mode llm), mas só aparece em details['threshold'] (campo
    informativo) — nunca na decisão (ver
    test_page_classifier_llm_isinstance_ignora_threshold_na_decisao)."""
    geral = tmp_path / "representativo_google_geral.txt"
    geral.write_text("texto geral", encoding="utf-8")

    a1 = _cli_namespace(rep_file=str(geral), page_threshold=0.0, output_dir=str(tmp_path / "o1"))
    a2 = _cli_namespace(rep_file=str(geral), page_threshold=0.99, output_dir=str(tmp_path / "o2"))
    pipe1 = runner.build_pipeline(a1)
    pipe2 = runner.build_pipeline(a2)
    assert pipe1.page_classifier.threshold == 0.0
    assert pipe2.page_classifier.threshold == 0.99
    # ambos compartilham o mesmo scorer LLM (mesmo mecanismo de decisão).
    assert type(pipe1.page_classifier.scorer).__name__ == "LLMScorer"
    assert type(pipe2.page_classifier.scorer).__name__ == "LLMScorer"


def test_comando_definitivo_nao_precisa_das_tres_flags_de_threshold(tmp_path):
    """--threshold/--emb-threshold/--page-threshold têm default no CLI de
    crawl_massive.py (omissíveis) — confirma que build_pipeline aceita um
    namespace SEM esses três atributos setados explicitamente (usando os
    defaults do argparse, nunca lidos para mode=='llm' de forma que altere
    decisão) sem levantar exceção."""
    geral = tmp_path / "representativo_google_geral.txt"
    geral.write_text("texto geral", encoding="utf-8")
    ns = _cli_namespace(rep_file=str(geral), output_dir=str(tmp_path / "out"))
    # namespace já inclui threshold/emb_threshold/page_threshold com os
    # DEFAULTS do CLI (0.28/0.30/0.20) — o teste confirma que build_pipeline
    # não falha e produz um LLMScorer, independentemente desses valores.
    pipe = runner.build_pipeline(ns)
    assert type(pipe.scorer).__name__ == "LLMScorer"
