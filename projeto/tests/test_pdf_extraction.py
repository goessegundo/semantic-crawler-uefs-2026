"""
Testes de suporte a PDF textual (orientação de 2026-07-10, segundo ajuste).

Cobre: focused_crawler.downloader (detecção de PDF), focused_crawler.textproc
(extract_pdf_text) e focused_crawler.scoring.page_classifier (dispatch PDF vs
HTML, mesma representação/critério comum, PENDENTE nunca REJECT).

Fixtures de PDF são geradas em memória (reportlab para texto real, pypdf para
página em branco) — testes determinísticos, sem depender de rede.
"""

from __future__ import annotations

import io

import pytest

from focused_crawler.downloader import _is_pdf, DownloadResult
from focused_crawler.textproc import extract_pdf_text, assess_content, MIN_CONTENT_CHARS
from focused_crawler.scoring.page_classifier import PageClassifier


# ---------------------------------------------------------------------------
# Fixtures de PDF (sem rede)
# ---------------------------------------------------------------------------

def _pdf_textual(texto: str) -> bytes:
    from reportlab.pdfgen import canvas
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    y = 750
    for linha in [texto[i:i + 90] for i in range(0, len(texto), 90)]:
        c.drawString(72, y, linha)
        y -= 14
        if y < 50:
            c.showPage()
            y = 750
    c.save()
    return buf.getvalue()


def _pdf_sem_texto() -> bytes:
    from pypdf import PdfWriter
    w = PdfWriter()
    w.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


_TEXTO_TEA = (
    "O transtorno do espectro autista afeta a comunicacao e o comportamento. "
    "Este artigo discute diagnostico, intervencao e apoio familiar para TEA. "
) * 5  # bem acima de MIN_CONTENT_CHARS


# ---------------------------------------------------------------------------
# downloader._is_pdf
# ---------------------------------------------------------------------------

def test_is_pdf_por_content_type():
    assert _is_pdf("application/pdf", "https://exemplo.org/artigo") is True
    assert _is_pdf("application/pdf; charset=binary", "https://exemplo.org/x") is True


def test_is_pdf_por_extensao_url_quando_sem_content_type():
    assert _is_pdf(None, "https://exemplo.org/documento.pdf") is True
    assert _is_pdf("", "https://exemplo.org/documento.PDF") is True


def test_is_pdf_falso_para_html():
    assert _is_pdf("text/html; charset=utf-8", "https://exemplo.org/pagina") is False
    assert _is_pdf(None, "https://exemplo.org/pagina") is False


# ---------------------------------------------------------------------------
# textproc.extract_pdf_text
# ---------------------------------------------------------------------------

def test_extract_pdf_text_pdf_textual_extrai_conteudo():
    data = _pdf_textual(_TEXTO_TEA)
    clean, error = extract_pdf_text(data)
    assert error is None
    assert clean.clean_chars > 0
    assert "autista" in clean.text.lower() or "TEA" in clean.text


def test_extract_pdf_text_sem_texto_extraivel_nao_e_erro():
    data = _pdf_sem_texto()
    clean, error = extract_pdf_text(data)
    assert error is None            # leitura OK, só não há texto (não é falha de parsing)
    assert clean.clean_chars == 0


def test_extract_pdf_text_corrompido_e_erro():
    clean, error = extract_pdf_text(b"isso definitivamente nao e um PDF valido \x00\x01\x02")
    assert error == "pdf_extraction_failed"
    assert clean.clean_chars == 0


def test_extract_pdf_text_bytes_vazios_e_erro():
    clean, error = extract_pdf_text(b"")
    assert error == "pdf_extraction_failed"


# ---------------------------------------------------------------------------
# PageClassifier — dispatch PDF, mesma representação/critério que HTML
# ---------------------------------------------------------------------------

class _PageScorer:
    def __init__(self, decision, score=0.0, status="COMPLETED"):
        self.decision = decision
        self.score = score
        self.status = status
        self.calls = 0
        self.last_text = None

    def classify_page(self, text, url):
        self.calls += 1
        self.last_text = text
        return self.decision, self.score, self.status


def test_classify_pdf_textual_segue_para_classificacao_normal():
    """Requer enable_pdf_text=True — PDF é desabilitado por padrão (2026-07-11)."""
    data = _pdf_textual(_TEXTO_TEA)
    scorer = _PageScorer("ACCEPT", score=0.6)
    pc = PageClassifier(scorer=scorer, threshold=0.30, enable_pdf_text=True)

    decision, details = pc.classify("", "http://x/artigo.pdf", is_pdf=True, raw_bytes=data)

    assert decision == "ACCEPT"
    assert details["status"] == "COMPLETED"
    assert details["clean_text_chars"] > 0
    assert scorer.calls == 1                                   # uma única avaliação, como HTML
    assert details["sent_text_chars"] == details["clean_text_chars"]  # mesma repr., sem corte


def test_classify_pdf_sem_texto_extraivel_e_pendente_nao_reject():
    data = _pdf_sem_texto()
    scorer = _PageScorer("ACCEPT")
    pc = PageClassifier(scorer=scorer, threshold=0.30, enable_pdf_text=True)

    decision, details = pc.classify("", "http://x/vazio.pdf", is_pdf=True, raw_bytes=data)

    assert decision is None
    assert details["status"] == "FAILED"
    assert details["reason"] == "pdf_no_extractable_text"
    assert scorer.calls == 0                                    # nem chega a classificar


def test_classify_pdf_corrompido_e_pendente_nao_reject():
    scorer = _PageScorer("ACCEPT")
    pc = PageClassifier(scorer=scorer, threshold=0.30, enable_pdf_text=True)

    decision, details = pc.classify(
        "", "http://x/corrompido.pdf", is_pdf=True, raw_bytes=b"lixo binario invalido \x00\x01"
    )

    assert decision is None
    assert details["status"] == "FAILED"
    assert details["reason"] == "pdf_extraction_failed"
    assert scorer.calls == 0


def test_classify_html_comum_continua_funcionando_sem_is_pdf():
    """Regressão: is_pdf=False (default) não muda o comportamento HTML já testado."""
    html = f"<html><body><p>{_TEXTO_TEA}</p></body></html>"
    scorer = _PageScorer("ACCEPT", score=0.6)
    pc = PageClassifier(scorer=scorer, threshold=0.30)

    decision, details = pc.classify(html, "http://x/pagina.html")

    assert decision == "ACCEPT"
    assert details["status"] == "COMPLETED"
    assert scorer.calls == 1


# ---------------------------------------------------------------------------
# PDF desabilitado por padrão (orientação de 2026-07-11)
# ---------------------------------------------------------------------------

def test_pdf_desabilitado_por_padrao_e_pendente_sem_chamar_scorer():
    """enable_pdf_text default é False: PDF vira PENDENTE/pdf_disabled ANTES
    de qualquer extração ou chamada ao scorer — mesmo com um PDF perfeitamente
    textual disponível."""
    data = _pdf_textual(_TEXTO_TEA)
    scorer = _PageScorer("ACCEPT", score=0.6)
    pc = PageClassifier(scorer=scorer, threshold=0.30)   # enable_pdf_text não passado -> False

    decision, details = pc.classify("", "http://x/artigo.pdf", is_pdf=True, raw_bytes=data)

    assert decision is None
    assert details["status"] == "FAILED"
    assert details["reason"] == "pdf_disabled"
    assert details["clean_text_chars"] == 0
    assert details["sent_text_chars"] == 0
    assert scorer.calls == 0        # nem a extração nem o scorer são acionados


def test_pdf_desabilitado_explicitamente_mesmo_resultado():
    scorer = _PageScorer("ACCEPT")
    pc = PageClassifier(scorer=scorer, threshold=0.30, enable_pdf_text=False)

    decision, details = pc.classify("", "http://x/qualquer.pdf", is_pdf=True, raw_bytes=b"nao importa")

    assert decision is None
    assert details["reason"] == "pdf_disabled"
    assert scorer.calls == 0


def test_pdf_desabilitado_nao_afeta_html_no_mesmo_classifier():
    """O mesmo PageClassifier (enable_pdf_text=False) continua classificando
    HTML normalmente — a restrição é só para is_pdf=True."""
    html = f"<html><body><p>{_TEXTO_TEA}</p></body></html>"
    scorer = _PageScorer("ACCEPT", score=0.6)
    pc = PageClassifier(scorer=scorer, threshold=0.30)  # PDF desabilitado (default)

    decision, details = pc.classify(html, "http://x/pagina.html", is_pdf=False)

    assert decision == "ACCEPT"
    assert details["status"] == "COMPLETED"
    assert scorer.calls == 1


# ---------------------------------------------------------------------------
# downloader.DownloadResult — is_pdf/raw_bytes não vazam no record (JSON)
# ---------------------------------------------------------------------------

def test_download_result_to_record_nao_inclui_bytes():
    dl = DownloadResult(
        url="http://x/a.pdf", download_status="COMPLETED", http_status=200,
        content_type="application/pdf", is_pdf=True, raw_bytes=b"conteudo binario",
    )
    rec = dl.to_record()
    assert "raw_bytes" not in rec
    assert "html" not in rec
    assert rec["is_pdf"] is True
    assert rec["content_type"] == "application/pdf"


# ---------------------------------------------------------------------------
# metrics — PENDENTE (inclusive motivos de PDF) continua fora das métricas
# ---------------------------------------------------------------------------

def test_metrics_exclui_pendente_pdf_das_metricas_tematicas():
    from focused_crawler import metrics

    rows = [
        {
            "url": "http://x/a.pdf", "pre_decision": "ACCEPT", "pre_status": "COMPLETED",
            "pre_reason": "", "download_status": "COMPLETED", "download_reason": "",
            "post_decision": None, "post_status": "FAILED", "post_reason": "pdf_no_extractable_text",
            "stored": False, "language": "", "pre_score": 0.5, "post_score": 0.0,
            "pre_cost": 0.0, "post_cost": 0.0, "total_url_ms": 100,
        },
    ]
    gold = {"http://x/a.pdf": "ACCEPT"}  # mesmo com gold ACCEPT, PENDENTE fica fora do cálculo
    post = metrics.post_observed_metrics(rows, gold)
    assert post["n_post_classified"] == 0        # post_status != COMPLETED → não entra
    assert post["n_evaluated_vs_gold"] == 0

    bd = metrics.technical_failure_breakdown(rows)
    assert bd["by_stage"]["post"]["pdf_no_extractable_text"] == 1
