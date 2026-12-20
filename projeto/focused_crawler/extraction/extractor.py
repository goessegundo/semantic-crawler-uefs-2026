from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from ..textproc import extract_clean_text

# ---------------------------------------------------------------------------
# Léxico de entidades TEA (PT + EN) para spotting no texto
# ---------------------------------------------------------------------------
_TEA_ENTITIES: List[str] = [
    # Termos nucleares
    "autismo", "autista", "autistas", "autism", "autistic",
    "transtorno do espectro autista", "transtorno do espectro",
    "tea", "asd",
    # Diagnóstico
    "dsm-5", "dsm-iv", "dsm", "cid-10", "cid-11",
    "diagnóstico", "avaliação diagnóstica", "triagem",
    "adi-r", "ados", "m-chat", "cars",
    # Clínica
    "neurodesenvolvimento", "neurodivergente", "neurodiversidade",
    "déficit cognitivo", "déficit social", "comprometimento",
    "comportamento repetitivo", "comportamento restrito",
    "comunicação social", "interação social",
    "hipersensibilidade", "hiposensibilidade",
    "estereotipia", "ecolalia",
    "meltdown", "shutdown",
    # Tratamento / intervenção
    "aba", "análise do comportamento aplicada",
    "terapia ocupacional", "fonoaudiologia", "fisioterapia",
    "intervenção precoce", "estimulação precoce",
    "terapia cognitivo-comportamental", "tcc",
    "integração sensorial",
    # Educação / inclusão
    "inclusão escolar", "educação especial", "educação inclusiva",
    "adaptação curricular", "plano educacional individualizado", "pei",
    "sala de recursos", "aee", "atendimento educacional especializado",
    # Legislação / política (Brasil)
    "lei berenice piana", "lei 12.764",
    "política nacional de proteção", "caps", "cras",
    "benefício de prestação continuada", "bpc",
    # Comorbidades frequentes
    "tdah", "deficit de atenção", "hiperatividade",
    "epilepsia", "ansiedade", "depressão",
    "deficiência intelectual",
    # Genética / etiologia
    "síndrome de asperger", "asperger",
    "síndrome de rett", "x frágil",
    # Organizações / referências
    "ama", "autismo e realidade", "abraça",
    "who", "oms", "cdc", "inep",
]

# Pré-compila padrões para matching eficiente (palavra inteira, case-insensitive)
_ENTITY_PATTERNS = [
    (ent, re.compile(r"\b" + re.escape(ent) + r"\b", re.IGNORECASE))
    for ent in _TEA_ENTITIES
]

# ---------------------------------------------------------------------------
# Heurísticas de tipo de fonte
# ---------------------------------------------------------------------------
_SOURCE_RULES: List[tuple[str, List[str]]] = [
    ("academic", [
        "scielo", "pubmed", "scholar", "lattes", ".edu", "revista",
        "journal", "periodico", "doi.org", "research", "repositorio",
        "teses", "dissertacao", "artigo", "academic", "springer",
        "elsevier", "wiley", "nature.com",
    ]),
    ("government", [
        ".gov.br", ".gov.", "ministerio", "ministério", "saude.gov",
        "mec.gov", "mds.gov", "conass", "conasems", "anvisa",
        "fiocruz", "inca",
    ]),
    ("ngo", [
        ".org.br", ".org/", "associacao", "associação", "instituto",
        "fundacao", "fundação", "ong", "ngo", "autismoerealidade",
        "abraca", "ama.org",
    ]),
    ("news", [
        "folha.uol", "globo.com", "estadao", "uol.com.br",
        "g1.globo", "bbc", "cnn", "agencia", "agência",
        "noticia", "notícia", "jornal", "news",
    ]),
]


def _classify_source(url: str) -> str:
    url_lower = url.lower()
    for source_type, patterns in _SOURCE_RULES:
        for pat in patterns:
            if pat in url_lower:
                return source_type
    return "general"


# ---------------------------------------------------------------------------
# Detecção de idioma (heurística simples PT vs EN)
# ---------------------------------------------------------------------------
_PT_MARKERS = re.compile(
    r"\b(autismo|diagnóstico|criança|saúde|tratamento|espectro|"
    r"desenvolvimento|educação|inclusão|comportamento)\b",
    re.IGNORECASE,
)
_EN_MARKERS = re.compile(
    r"\b(autism|diagnosis|child|health|treatment|spectrum|"
    r"development|education|inclusion|behavior|behaviour)\b",
    re.IGNORECASE,
)


def _detect_language(text: str) -> str:
    sample = text[:1000]
    pt = len(_PT_MARKERS.findall(sample))
    en = len(_EN_MARKERS.findall(sample))
    if pt >= en:
        return "pt"
    if en > pt:
        return "en"
    return "pt"


# ---------------------------------------------------------------------------
# Extração de data
# ---------------------------------------------------------------------------
_DATE_PATTERNS = [
    re.compile(r"(\d{4}-\d{2}-\d{2})"),                         # ISO 8601
    re.compile(r"(\d{2}/\d{2}/\d{4})"),                         # dd/mm/yyyy
    re.compile(r"(\d{1,2}\s+de\s+\w+\s+de\s+\d{4})", re.I),   # 12 de abril de 2024
]


def _extract_date(soup: BeautifulSoup) -> Optional[str]:
    for prop in ("article:published_time", "datePublished", "date"):
        tag = soup.find("meta", attrs={"property": prop}) or \
              soup.find("meta", attrs={"name": prop})
        if tag and tag.get("content"):
            return tag["content"][:10]

    time_tag = soup.find("time")
    if time_tag:
        dt = time_tag.get("datetime") or time_tag.get_text(strip=True)
        if dt:
            return dt[:10]

    text_sample = soup.get_text(separator=" ")[:2000]
    for pat in _DATE_PATTERNS:
        m = pat.search(text_sample)
        if m:
            return m.group(1)

    return None


# ---------------------------------------------------------------------------
# Registro estruturado
# ---------------------------------------------------------------------------
@dataclass
class StructuredRecord:
    url: str
    title: str
    date: Optional[str]
    language: str
    source_type: str
    excerpt: str
    main_text: str
    ontology_entities: List[str]
    key_sentences: List[str]
    score_url: float = 0.0
    score_page: float = 0.0
    decision_url: str = "N/A"
    decision_page: str = "N/A"
    crawl_depth: int = 0
    indexed_at: str = ""
    mode: str = ""        # ontology | llm | embedding
    rep_stem: str = ""    # stem do arquivo representativo usado (vazio para ontologia)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Extrator principal
# ---------------------------------------------------------------------------
class StructuredExtractor:
    """
    Extrai informações estruturadas do HTML de uma página coletada.

    Produz um StructuredRecord com:
      - Metadados: título, data, idioma, tipo de fonte
      - Conteúdo: texto limpo, excerto
      - Entidades TEA: termos do léxico encontrados no texto
      - Sentenças-chave: frases que contêm entidades TEA
      - Scores e decisões do crawler (URL + página)

    Uso:
        extractor = StructuredExtractor()
        record = extractor.extract(html, url, depth=0,
                                   score_url=0.66, decision_url="ACCEPT",
                                   score_page=0.81, decision_page="ACCEPT")
    """

    MAX_KEY_SENTENCES = 5
    MAX_EXCERPT_CHARS = 300

    def extract(
        self,
        html: str,
        url: str,
        depth: int = 0,
        score_url: float = 0.0,
        decision_url: str = "N/A",
        score_page: float = 0.0,
        decision_page: str = "N/A",
        extra_entities: Optional[List[str]] = None,
    ) -> Optional[StructuredRecord]:
        """
        Extrai um StructuredRecord do HTML.
        Retorna None se o HTML estiver vazio ou ilegível.

        extra_entities — termos adicionais (ex.: da ontologia) para spotting.
        """
        if not html or not html.strip():
            return None

        try:
            soup = BeautifulSoup(html, "html.parser")
        except Exception:
            return None

        # Metadados básicos
        title = self._extract_title(soup, url)
        date = _extract_date(soup)
        source_type = _classify_source(url)

        # Texto limpo — extrator ÚNICO compartilhado (focused_crawler.textproc)
        text = extract_clean_text(html).text
        if not text.strip():
            return None

        language = _detect_language(text)
        excerpt = text[: self.MAX_EXCERPT_CHARS].replace("\n", " ").strip()
        # main_text preserva o texto limpo INTEGRAL — sem teto de caracteres
        # (política metodológica: nenhum truncamento artificial do conteúdo
        # persistido). excerpt continua limitado (preview curto auxiliar).
        main_text = text

        # Entidades TEA
        all_entities = _TEA_ENTITIES + (extra_entities or [])
        ontology_entities = self._spot_entities(text, all_entities)

        # Sentenças-chave
        key_sentences = self._extract_key_sentences(text, ontology_entities)

        return StructuredRecord(
            url=url,
            title=title,
            date=date,
            language=language,
            source_type=source_type,
            excerpt=excerpt,
            main_text=main_text,
            ontology_entities=ontology_entities,
            key_sentences=key_sentences,
            score_url=score_url,
            score_page=score_page,
            decision_url=decision_url,
            decision_page=decision_page,
            crawl_depth=depth,
            indexed_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

    # ------------------------------------------------------------------
    def _extract_title(self, soup: BeautifulSoup, url: str = "") -> str:
        og = soup.find("meta", attrs={"property": "og:title"})
        if og and og.get("content", "").strip():
            return og["content"].strip()
        title_tag = soup.find("title")
        if title_tag:
            return title_tag.get_text(strip=True)
        h1 = soup.find("h1")
        if h1:
            return h1.get_text(strip=True)
        return urlparse(url).path if url else ""

    def _spot_entities(self, text: str, entities: List[str]) -> List[str]:
        """Retorna lista deduplicada de entidades encontradas no texto."""
        found: List[str] = []
        seen: set = set()
        for ent, pat in _ENTITY_PATTERNS:
            if ent in seen:
                continue
            if pat.search(text):
                found.append(ent)
                seen.add(ent)
        # entidades extras (sem padrão pré-compilado)
        extra_set = set(_TEA_ENTITIES)
        for ent in entities:
            if ent in extra_set or ent in seen:
                continue
            pat = re.compile(r"\b" + re.escape(ent) + r"\b", re.IGNORECASE)
            if pat.search(text):
                found.append(ent)
                seen.add(ent)
        return found

    def _extract_key_sentences(
        self, text: str, entities: List[str]
    ) -> List[str]:
        """
        Retorna até MAX_KEY_SENTENCES frases que contenham ao menos
        uma entidade TEA, ordenadas por número de entidades distintas.
        """
        if not entities:
            return []

        sentences = re.split(r"(?<=[.!?])\s+", text)
        entity_set = set(e.lower() for e in entities)

        scored: List[tuple[int, str]] = []
        for sent in sentences:
            if len(sent) < 20:
                continue
            sent_lower = sent.lower()
            hits = sum(1 for e in entity_set if e in sent_lower)
            if hits > 0:
                scored.append((hits, sent.strip()))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [s for _, s in scored[: self.MAX_KEY_SENTENCES]]
