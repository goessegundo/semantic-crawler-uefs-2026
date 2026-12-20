"""
Descoberta de links e proveniência — Etapa 4.

Corrige o descarte do texto âncora na expansão e preserva, para cada link
extraído: texto âncora, título do link, contexto textual (bloco pai), URL e
título da página de origem, profundidades e origem (seed). Quando a mesma URL
é descoberta várias vezes, as evidências são agregadas de forma determinística
(no máximo 3 âncoras e 3 contextos distintos para a pré-classificação).

O contexto é obtido determinísticamente do elemento de bloco que contém o link.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from urllib.parse import urldefrag, urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup

from .textproc import BOILERPLATE_TAGS

_CTX_BLOCKS = ("p", "li", "td", "th", "blockquote", "section", "article", "div")
_MAX_ANCHOR = 200
_MAX_CONTEXT = 300
_AGG_MAX = 3          # âncoras/contextos usados na pré-classificação
_STORE_CAP = 10       # evidências distintas guardadas por URL


def canonicalize(url: str) -> str:
    """
    Canonicaliza a URL de forma conservadora (não funde páginas distintas):
      - remove fragmento (#...)
      - minúsculas em esquema e host
      - remove portas padrão (:80 http, :443 https)
    Mantém path e query inalterados.
    """
    url, _ = urldefrag(url or "")
    p = urlparse(url)
    scheme = (p.scheme or "").lower()
    netloc = (p.netloc or "").lower()
    if scheme == "http" and netloc.endswith(":80"):
        netloc = netloc[:-3]
    elif scheme == "https" and netloc.endswith(":443"):
        netloc = netloc[:-4]
    return urlunparse((scheme, netloc, p.path, p.params, p.query, ""))


@dataclass
class LinkRecord:
    target_url: str
    source_url: str
    source_title: str
    source_depth: int
    target_depth: int
    anchor_text: str = ""
    link_title: str = ""
    surrounding_text: str = ""

    def to_record(self, seed_origins: List[str], is_new: bool) -> dict:
        return {
            "source_url": self.source_url,
            "source_title": self.source_title,
            "source_depth": self.source_depth,
            "target_url": self.target_url,
            "target_depth": self.target_depth,
            "anchor_text": self.anchor_text,
            "link_title": self.link_title,
            "surrounding_text": self.surrounding_text,
            "seed_origins": list(seed_origins),
            "is_new": is_new,
        }


def _surrounding_text(a_tag) -> str:
    """Texto do bloco pai que contém o link (determinístico)."""
    node = a_tag
    for _ in range(5):
        node = getattr(node, "parent", None)
        if node is None or getattr(node, "name", None) is None:
            break
        if node.name in _CTX_BLOCKS:
            txt = node.get_text(separator=" ", strip=True)
            if txt:
                return txt[:_MAX_CONTEXT]
    parent = getattr(a_tag, "parent", None)
    if parent is not None:
        return parent.get_text(separator=" ", strip=True)[:_MAX_CONTEXT]
    return ""


def extract_link_records(
    html: str, source_url: str, source_depth: int
) -> Tuple[str, List[LinkRecord]]:
    """
    Extrai o título da página de origem e um LinkRecord por URL (deduplicado
    dentro da página, preservando a primeira ocorrência e seu contexto).

    Os links são extraídos da REGIÃO DE CONTEÚDO: navegação, cabeçalho, rodapé e
    barras laterais (boilerplate) são removidos antes da extração. Fundamenta-se
    na *topical locality* (Davison, 2000): links no corpo do documento apontam
    para páginas topicamente relacionadas, enquanto links de template/navegação
    são estruturais e não carregam sinal temático.
    """
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return "", []

    # Título antes de remover boilerplate (fica em <head>, não em <header>).
    source_title = ""
    tt = soup.find("title")
    if tt and tt.get_text(strip=True):
        source_title = tt.get_text(strip=True)

    # Remove boilerplate → links vêm apenas da região de conteúdo.
    for tag in soup(BOILERPLATE_TAGS):
        tag.decompose()

    records: List[LinkRecord] = []
    seen: set = set()
    for a in soup.find_all("a", href=True):
        href = (a.get("href") or "").strip()
        if not href:
            continue
        target = canonicalize(urljoin(source_url, href))
        if urlparse(target).scheme not in ("http", "https"):
            continue
        if target in seen:
            continue
        seen.add(target)
        records.append(LinkRecord(
            target_url=target,
            source_url=source_url,
            source_title=source_title,
            source_depth=source_depth,
            target_depth=source_depth + 1,
            anchor_text=a.get_text(separator=" ", strip=True)[:_MAX_ANCHOR],
            link_title=(a.get("title") or "").strip()[:_MAX_ANCHOR],
            surrounding_text=_surrounding_text(a),
        ))
    return source_title, records


@dataclass
class LinkContext:
    """Sinais agregados disponíveis para a pré-classificação de uma URL."""
    url: str
    anchors: List[str] = field(default_factory=list)
    contexts: List[str] = field(default_factory=list)
    link_titles: List[str] = field(default_factory=list)
    source_titles: List[str] = field(default_factory=list)
    source_urls: List[str] = field(default_factory=list)
    seed_origins: List[str] = field(default_factory=list)
    min_depth: int = 0
    discovery_count: int = 0

    def anchor_text(self) -> str:
        return " | ".join(self.anchors[:_AGG_MAX])

    def link_title_text(self) -> str:
        return " | ".join(self.link_titles[:_AGG_MAX])

    def surrounding_text(self) -> str:
        return " ".join(self.contexts[:_AGG_MAX])[:900]

    def source_title_text(self) -> str:
        return " | ".join(self.source_titles[:_AGG_MAX])

    def embedding_context(self) -> str:
        parts = (self.anchors[:_AGG_MAX] + self.link_titles[:_AGG_MAX]
                 + self.contexts[:_AGG_MAX] + self.source_titles[:_AGG_MAX])
        return " ".join(p for p in parts if p)[:1500]


class ProvenanceStore:
    """
    Acumula evidências de proveniência por URL canônica. Cada URL é processada
    uma única vez, mas todas as descobertas contribuem com evidência.
    """

    def __init__(self) -> None:
        self._data: Dict[str, dict] = {}

    def _entry(self, url: str) -> dict:
        if url not in self._data:
            self._data[url] = {
                "anchors": [], "contexts": [], "link_titles": [],
                "source_titles": [], "source_urls": [], "seed_origins": [],
                "min_depth": None, "discovery_count": 0,
            }
        return self._data[url]

    @staticmethod
    def _push(lst: List[str], val: Optional[str]) -> None:
        v = (val or "").strip()
        if v and v not in lst and len(lst) < _STORE_CAP:
            lst.append(v)

    def add_seed(self, url: str, anchor: Optional[str] = None) -> None:
        d = self._entry(url)
        d["min_depth"] = 0
        d["discovery_count"] += 1
        self._push(d["anchors"], anchor)
        self._push(d["seed_origins"], url)

    def add_link(self, lr: LinkRecord, seed_origins: List[str]) -> None:
        d = self._entry(lr.target_url)
        d["discovery_count"] += 1
        d["min_depth"] = (lr.target_depth if d["min_depth"] is None
                          else min(d["min_depth"], lr.target_depth))
        self._push(d["anchors"], lr.anchor_text)
        self._push(d["link_titles"], lr.link_title)
        self._push(d["contexts"], lr.surrounding_text)
        self._push(d["source_titles"], lr.source_title)
        self._push(d["source_urls"], lr.source_url)
        for s in (seed_origins or []):
            self._push(d["seed_origins"], s)

    def to_dict(self) -> Dict[str, dict]:
        """Estado serializável (para checkpoint da coleta prolongada)."""
        return self._data

    @classmethod
    def from_dict(cls, data: Dict[str, dict]) -> "ProvenanceStore":
        store = cls()
        store._data = dict(data or {})
        return store

    def context_for(self, url: str, depth: int) -> LinkContext:
        d = self._data.get(url)
        if d is None:
            return LinkContext(url=url, min_depth=depth)
        return LinkContext(
            url=url,
            anchors=list(d["anchors"]),
            contexts=list(d["contexts"]),
            link_titles=list(d["link_titles"]),
            source_titles=list(d["source_titles"]),
            source_urls=list(d["source_urls"]),
            seed_origins=list(d["seed_origins"]),
            min_depth=d["min_depth"] if d["min_depth"] is not None else depth,
            discovery_count=d["discovery_count"],
        )
