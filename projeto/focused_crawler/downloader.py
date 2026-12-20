"""
Download de páginas com telemetria — desacoplado da decisão de persistência.

O download ocorre sempre que o conteúdo é necessário (pós-classificação,
extração de links, extração estruturada, indexação ou persistência). A opção
--save-pages controla APENAS se o HTML bruto é gravado em disco, não se a página
é baixada.

Falhas técnicas (timeout, DNS, SSL, HTTP 4xx/5xx, conteúdo vazio, tipo não
suportado, falha de decodificação) são registradas com download_status="FAILED"
e NUNCA são convertidas em decisão temática REJECT.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass
from typing import Optional

import requests

_UA = "Mozilla/5.0 (compatible; FocusedCrawler/1.0)"
# Pistas de content-type textual: só decodificamos texto quando plausível.
_TEXTUAL_HINTS = ("text/", "html", "xml", "json", "xhtml")


def _now_ms() -> int:
    return int(time.time() * 1000)


def _is_textual(content_type: Optional[str]) -> bool:
    if not content_type:
        return True  # desconhecido: tenta decodificar
    ct = content_type.lower()
    return any(h in ct for h in _TEXTUAL_HINTS)


def _is_pdf(content_type: Optional[str], url: str) -> bool:
    """
    Detecta PDF por Content-Type OU extensão da URL (qualquer um basta —
    alguns servidores mal configuram o header). Usado para decidir se a
    extração de texto vai pela rota de PDF
    (focused_crawler.textproc.extract_pdf_text) em vez da rota HTML.
    """
    ct = (content_type or "").lower()
    if "pdf" in ct:
        return True
    path = url.split("?", 1)[0].split("#", 1)[0].lower()
    return path.endswith(".pdf")


@dataclass
class DownloadResult:
    """Resultado de uma tentativa de download, com telemetria (exigência §8).

    url é a URL ORIGINAL requisitada (proveniência); final_url é a URL
    efetivamente servida após seguir redirecionamentos (requests segue
    redirects por padrão) — é o conteúdo de final_url que é classificado.
    redirect_chain preserva os saltos intermediários, quando houver.
    """
    url: str
    download_attempted: bool = True
    download_status: str = "FAILED"           # COMPLETED | FAILED
    http_status: Optional[int] = None         # status HTTP da resposta FINAL
    final_url: Optional[str] = None
    redirect_chain: Optional[list] = None     # URLs intermediárias, em ordem (vazio se sem redirect)
    content_type: Optional[str] = None        # Content-Type da resposta FINAL
    content_length: Optional[int] = None
    download_ms: int = 0
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    html: str = ""                            # texto decodificado (vazio se binário/falha)
    html_hash: Optional[str] = None           # sha256 dos bytes crus
    text_hash: Optional[str] = None           # sha256 do texto decodificado
    is_pdf: bool = False                      # Content-Type ou extensão da URL indicam PDF
    raw_bytes: Optional[bytes] = None         # bytes crus, só quando is_pdf (p/ extração de texto)

    def to_record(self) -> dict:
        """Registro para downloads.jsonl — não inclui conteúdo/bytes, apenas hashes/metadados."""
        d = asdict(self)
        d.pop("html", None)
        d.pop("raw_bytes", None)
        return d


def download(url: str, timeout_s: float = 10.0) -> DownloadResult:
    """
    Baixa uma URL e devolve um DownloadResult com telemetria completa.
    Nunca levanta exceção de rede: falhas viram download_status="FAILED".
    """
    t0 = _now_ms()
    try:
        r = requests.get(url, timeout=timeout_s, headers={"User-Agent": _UA})
    except requests.exceptions.Timeout as e:
        # Normalizado para "download_timeout" (em vez do nome cru da exceção,
        # ex. ConnectTimeout/ReadTimeout) para permitir contabilizar timeout
        # separadamente na análise operacional — nunca vira REJECT.
        return DownloadResult(
            url=url,
            download_status="FAILED",
            error_type="download_timeout",
            error_message=str(e)[:300],
            download_ms=_now_ms() - t0,
        )
    except requests.exceptions.RequestException as e:
        return DownloadResult(
            url=url,
            download_status="FAILED",
            error_type=type(e).__name__,
            error_message=str(e)[:300],
            download_ms=_now_ms() - t0,
        )

    dl = DownloadResult(
        url=url,
        http_status=r.status_code,
        final_url=str(getattr(r, "url", url)),
        redirect_chain=[str(h.url) for h in getattr(r, "history", [])] or [],
        content_type=r.headers.get("Content-Type"),
        download_ms=_now_ms() - t0,
    )
    dl.is_pdf = _is_pdf(dl.content_type, dl.final_url or url)

    raw = r.content or b""
    dl.html_hash = hashlib.sha256(raw).hexdigest() if raw else None

    cl = r.headers.get("Content-Length")
    try:
        dl.content_length = int(cl) if cl is not None else len(raw)
    except (TypeError, ValueError):
        dl.content_length = len(raw)

    # Erro HTTP não vira REJECT — apenas status técnico FAILED.
    if r.status_code >= 400:
        dl.download_status = "FAILED"
        dl.error_type = f"HTTP{r.status_code}"
        dl.error_message = f"HTTP status {r.status_code}"
        return dl

    if _is_textual(dl.content_type):
        text = ""
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            r.encoding = r.apparent_encoding or "latin-1"
            try:
                text = r.text
            except Exception as e:  # falha de decodificação — não é REJECT
                dl.error_type = "DecodeError"
                dl.error_message = str(e)[:300]
                text = ""
        dl.html = text
        dl.text_hash = (
            hashlib.sha256(text.encode("utf-8", "replace")).hexdigest() if text else None
        )
    else:
        # Conteúdo não textual (ex.: PDF/binário): download bem-sucedido, sem texto
        # decodificado aqui. Para PDF, preserva os bytes crus — a extração de
        # texto acontece em focused_crawler.textproc.extract_pdf_text, mantendo
        # este módulo focado em transporte/telemetria, não em parsing de formato.
        dl.html = ""
        if dl.is_pdf:
            dl.raw_bytes = raw

    dl.download_status = "COMPLETED"
    return dl
