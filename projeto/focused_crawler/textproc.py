"""
Extração textual — componente ÚNICO compartilhado por todas as abordagens
(ontologia, embeddings, LLMs e extração estruturada).

Objetivos (exigências §9 e §10):
  - remover scripts, estilos, navegação, cabeçalhos, rodapés, formulários e
    boilerplate;
  - preservar título, meta description, subtítulos, parágrafos e listas, na
    ordem textual, sem duplicações consecutivas;
  - registrar tamanho original (HTML) e tamanho limpo;
  - avaliar se o texto extraído é suficiente para julgamento temático (não
    processável → PENDENTE, nunca REJECT), de forma IDÊNTICA para todas as
    abordagens, antes de qualquer classificação.

Nenhum classificador deve receber HTML bruto: todos operam sobre a mesma
representação textual produzida aqui — uma representação ÚNICA por página
(sem segmentação em blocos; decisão da orientação de 2026-07-10, ver
NOTA_METODOLOGICA.md).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from bs4 import BeautifulSoup

# Elementos de boilerplate/template (navegação, cabeçalho, rodapé, barras
# laterais…) — removidos tanto na extração de TEXTO quanto na extração de LINKS,
# para que os links seguidos venham da região de CONTEÚDO (topical locality).
BOILERPLATE_TAGS = ["script", "style", "nav", "header", "footer", "aside",
                    "form", "noscript", "svg", "button", "iframe", "figure"]
_REMOVE_TAGS = BOILERPLATE_TAGS  # compat interno
_BLOCK_TAGS = ["h1", "h2", "h3", "h4", "p", "li", "td", "th", "blockquote", "article"]

# ── Suficiência de conteúdo (orientação de 2026-07-10) ──────────────────────
# Página com texto limpo abaixo deste limiar não tem base textual suficiente
# para julgamento temático — vira PENDENTE (status="FAILED", reason=
# "insufficient_content"), nunca REJECT. Valor conservador: uma página real
# de conteúdo (mesmo curta) costuma passar disso; páginas de erro, splash ou
# somente-JS costumam ficar abaixo.
MIN_CONTENT_CHARS = 200

# Padrões (PT/EN) que indicam página bloqueada, com CAPTCHA, exigindo login ou
# paywall — não é conteúdo "sobre o domínio nem fora dele": é conteúdo NÃO
# OBSERVADO. Lista conservadora e comum a todas as abordagens (aplicada aqui,
# antes de qualquer scorer), para não favorecer nenhuma delas.
_BLOCKER_PATTERNS = re.compile(
    r"(captcha|verifique que você não é um robô|prove que você não é um robô|"
    r"i'm not a robot|are you a human|access denied|acesso negado|"
    r"403 forbidden|checking your browser|just a moment\.{0,3}|"
    r"enable javascript|ative o javascript|habilite o javascript|"
    r"faça login para continuar|faça login para acessar|"
    r"log in to continue|sign in to continue|please log in|"
    r"assine para continuar|assine para ler|subscribe to continue|"
    r"subscribe to read|conteúdo exclusivo para assinantes|"
    r"esse conteúdo é exclusivo para assinantes|paywall)",
    re.IGNORECASE,
)


def assess_content(clean_text: str) -> Tuple[bool, Optional[str]]:
    """
    Avalia se o texto limpo extraído é suficiente para julgamento temático.

    Retorna (processable, reason):
      - (True, None)                         — texto suficiente, segue para classificação
      - (False, "empty_text")                — sem texto algum (ex.: PDF/binário, falha de extração)
      - (False, "insufficient_content")      — texto presente, mas abaixo de MIN_CONTENT_CHARS
      - (False, "blocked_or_gated")          — padrão de CAPTCHA/login/paywall detectado

    Aplicado IDENTICAMENTE a todas as abordagens (ontologia/embedding/LLM),
    antes de qualquer scorer — nunca produz REJECT, apenas PENDENTE/FAILED.
    """
    text = (clean_text or "").strip()
    if not text:
        return False, "empty_text"
    if _BLOCKER_PATTERNS.search(text[:3000]):
        return False, "blocked_or_gated"
    if len(text) < MIN_CONTENT_CHARS:
        return False, "insufficient_content"
    return True, None


@dataclass
class CleanText:
    title: str
    meta_description: str
    text: str          # texto limpo completo (título + meta + corpo), em ordem
    raw_chars: int     # tamanho do HTML original
    clean_chars: int   # tamanho do texto limpo


def extract_clean_text(html: str) -> CleanText:
    """Extrai texto limpo e ordenado de um HTML, removendo boilerplate."""
    raw_chars = len(html or "")
    if not html:
        return CleanText("", "", "", 0, 0)

    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return CleanText("", "", "", raw_chars, 0)

    for tag in soup(_REMOVE_TAGS):
        tag.decompose()

    title = ""
    tt = soup.find("title")
    if tt and tt.get_text(strip=True):
        title = tt.get_text(strip=True)

    meta = ""
    md = soup.find("meta", attrs={"name": re.compile(r"description", re.I)})
    if md and (md.get("content") or "").strip():
        meta = md["content"].strip()

    parts: List[str] = []
    if title:
        parts.append(title)
    if meta:
        parts.append(meta)

    prev = None
    for tag in soup.find_all(_BLOCK_TAGS):
        s = tag.get_text(separator=" ", strip=True)
        if s and s != prev:  # remove duplicações consecutivas evidentes
            parts.append(s)
            prev = s

    text = re.sub(r"\s+", " ", " ".join(parts)).strip()
    return CleanText(title, meta, text, raw_chars, len(text))


def extract_pdf_text(raw_bytes: bytes) -> Tuple[CleanText, Optional[str]]:
    """
    Extrai texto de um PDF (rota alternativa à extração HTML, usada quando o
    download identifica Content-Type ou extensão de PDF — ver
    focused_crawler.downloader._is_pdf).

    Retorna (CleanText, error_reason):
      - error_reason=None e clean_chars>0  → extração OK, texto suficiente
        para seguir ao mesmo filtro assess_content() usado por HTML (mesmo
        critério comum a todas as abordagens);
      - error_reason=None e clean_chars==0 → PDF lido com sucesso mas SEM
        texto extraível (ex.: PDF escaneado/imagem) — não é erro de leitura,
        é ausência de camada de texto. O chamador (PageClassifier) relabela
        isso como reason="pdf_no_extractable_text" (PENDENTE, nunca REJECT);
      - error_reason="pdf_extraction_failed" → falha ao ABRIR/parsear o PDF
        (corrompido, protegido por senha, referência cruzada quebrada, etc.).

    Sem OCR: PDFs só de imagem (sem camada de texto) sempre retornam
    clean_chars==0 aqui — ficam como PENDENTE, não são "lidos" via OCR. Essa é
    uma limitação conhecida e documentada (ver NOTA_METODOLOGICA.md), não um
    bug: implementar OCR está fora do escopo desta mudança.
    """
    try:
        from pypdf import PdfReader
    except Exception:
        # Biblioteca indisponível no ambiente — falha técnica, não crasha o
        # crawler. PENDENTE com motivo específico para diagnóstico.
        return CleanText("", "", "", len(raw_bytes or b""), 0), "pdf_extraction_failed"

    raw_chars = len(raw_bytes or b"")
    if not raw_bytes:
        return CleanText("", "", "", 0, 0), "pdf_extraction_failed"

    try:
        import io
        reader = PdfReader(io.BytesIO(raw_bytes))
        if getattr(reader, "is_encrypted", False):
            try:
                reader.decrypt("")  # só tenta senha vazia; não força criptografia
            except Exception:
                pass
        parts: List[str] = []
        for page in reader.pages:
            try:
                t = page.extract_text() or ""
            except Exception:
                t = ""
            if t.strip():
                parts.append(t.strip())
        text = re.sub(r"\s+", " ", " ".join(parts)).strip()
    except Exception:
        return CleanText("", "", "", raw_chars, 0), "pdf_extraction_failed"

    return CleanText("", "", text, raw_chars, len(text)), None


# ── Detecção de idioma (heurística PT vs EN por marcadores) ────────────────────
_PT_MARKERS = re.compile(
    r"\b(autismo|diagnóstico|criança|saúde|tratamento|espectro|desenvolvimento|"
    r"educação|inclusão|comportamento|pesquisa|estudo|transtorno)\b", re.IGNORECASE)
_EN_MARKERS = re.compile(
    r"\b(autism|diagnosis|child|children|health|treatment|spectrum|development|"
    r"education|inclusion|behavior|behaviour|research|study|disorder)\b", re.IGNORECASE)


def detect_language(text: str) -> str:
    """
    Detecta o idioma do conteúdo: 'pt' | 'en' | '' (sem sinal).

    Heurística ENVIESADA AO PORTUGUÊS (contexto brasileiro): periódicos BR
    bilíngues frequentemente exibem o abstract em INGLÊS na landing page, mesmo
    sendo recursos em português. Por isso só classificamos 'en' quando o inglês
    DOMINA e o sinal em português é FRACO (< 3 marcadores). Assim, páginas com
    conteúdo PT substancial permanecem 'pt' (em escopo), e apenas páginas
    genuinamente estrangeiras (sem PT) são 'en'. Determinística.
    """
    sample = (text or "")[:5000]
    pt = len(_PT_MARKERS.findall(sample))
    en = len(_EN_MARKERS.findall(sample))
    if pt == 0 and en == 0:
        return ""
    if en > pt and pt < 3:
        return "en"
    return "pt"
