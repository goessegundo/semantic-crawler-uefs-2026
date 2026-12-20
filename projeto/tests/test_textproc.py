"""
Testes da Etapa 3 — extrator único e avaliação de suficiência de conteúdo
(textproc). Desde 2026-07-10 não há mais segmentação em blocos: cada página
gera uma única representação textual, avaliada por assess_content antes de
qualquer classificação.
"""

from __future__ import annotations

from focused_crawler.textproc import extract_clean_text, assess_content, MIN_CONTENT_CHARS


def test_extract_clean_text_remove_boilerplate_preserva_conteudo():
    html = (
        "<html><head><title>Autismo TEA</title>"
        '<meta name="description" content="Sobre o TEA"></head>'
        "<body><nav>menu principal</nav><script>var x=1</script>"
        "<h1>O que e TEA</h1>"
        "<p>O transtorno do espectro autista afeta a comunicacao.</p>"
        "<footer>rodape do site</footer></body></html>"
    )
    clean = extract_clean_text(html)
    # boilerplate removido
    assert "menu principal" not in clean.text
    assert "var x" not in clean.text
    assert "rodape" not in clean.text
    # conteúdo preservado (título, meta, corpo)
    assert "Autismo TEA" in clean.text
    assert "Sobre o TEA" in clean.text
    assert "transtorno do espectro autista" in clean.text
    assert clean.clean_chars == len(clean.text)
    assert clean.raw_chars == len(html)


def test_extract_clean_text_vazio():
    clean = extract_clean_text("")
    assert clean.text == "" and clean.clean_chars == 0


def test_assess_content_texto_vazio_e_pendente():
    ok, reason = assess_content("")
    assert ok is False
    assert reason == "empty_text"


def test_assess_content_texto_curto_e_insuficiente():
    ok, reason = assess_content("Ola")
    assert ok is False
    assert reason == "insufficient_content"


def test_assess_content_texto_suficiente_processavel():
    texto = "O transtorno do espectro autista afeta a comunicacao. " * 10
    assert len(texto) >= MIN_CONTENT_CHARS
    ok, reason = assess_content(texto)
    assert ok is True
    assert reason is None


def test_assess_content_bloqueio_captcha_e_pendente():
    texto = ("Por favor, complete o CAPTCHA para continuar. " * 10)
    ok, reason = assess_content(texto)
    assert ok is False
    assert reason == "blocked_or_gated"


def test_assess_content_paywall_e_pendente():
    texto = ("Esse conteúdo é exclusivo para assinantes. " * 10)
    ok, reason = assess_content(texto)
    assert ok is False
    assert reason == "blocked_or_gated"


def test_assess_content_login_e_pendente():
    texto = ("Faça login para continuar lendo este artigo completo agora mesmo. " * 5)
    ok, reason = assess_content(texto)
    assert ok is False
    assert reason == "blocked_or_gated"


def test_detect_language():
    from focused_crawler.textproc import detect_language
    assert detect_language("O autismo e o diagnóstico da criança e o tratamento") == "pt"
    assert detect_language("autism diagnosis in children and treatment research") == "en"
    assert detect_language("xyz 123 qwerty lorem") == ""   # sem sinal
    assert detect_language("") == ""


def test_detect_language_pt_bias_bilingue():
    """Página BR bilíngue (PT substancial + abstract EN) → PT (não excluir);
    inglês puro (sem PT) → EN."""
    from focused_crawler.textproc import detect_language
    bilingue = ("O transtorno do espectro autista e o desenvolvimento da criança. "
                "Autism spectrum disorder research on child development and treatment.")
    assert detect_language(bilingue) == "pt"      # PT=4, EN=7 → mantém PT (viés)
    assert detect_language("autism spectrum disorder diagnosis and treatment in children") == "en"
