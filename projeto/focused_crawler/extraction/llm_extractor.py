from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

try:
    from google import genai as _genai          # type: ignore
    from google.genai import types as _genai_types  # type: ignore
except Exception:
    _genai = None
    _genai_types = None

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

import os

from .extractor import StructuredRecord


_EXTRACTION_PROMPT = """
Você é um extrator de informações estruturadas especializado no domínio do
Transtorno do Espectro Autista (TEA).

Analise o conteúdo HTML/texto a seguir e extraia as informações solicitadas.

URL DA PÁGINA:
\"\"\"{url}\"\"\"

CONTEÚDO DA PÁGINA (até 4000 caracteres):
\"\"\"{content}\"\"\"

TAREFA:
Extraia as informações abaixo e retorne EXCLUSIVAMENTE um objeto JSON válido,
sem markdown, sem explicações, sem texto adicional.

CAMPOS OBRIGATÓRIOS:
- "title": título da página (string, máx. 200 chars)
- "date": data de publicação no formato YYYY-MM-DD, ou null se não encontrada
- "language": idioma principal — "pt" ou "en"
- "source_type": tipo da fonte — um de: "academic", "government", "ngo", "news", "general"
- "summary": resumo do conteúdo em 2-3 frases (português)
- "entities": lista de até 15 termos/conceitos do domínio TEA presentes no texto
  (ex.: ["autismo", "ABA", "diagnóstico", "DSM-5", "intervenção precoce"])
- "key_sentences": lista de até 5 frases do texto original que melhor representam
  o conteúdo temático sobre TEA

REGRAS:
- "source_type" deve refletir a origem: universidade/periódico=academic,
  governo/ministério=government, ONG/associação=ngo, jornal/blog=news, demais=general
- "entities" deve conter apenas termos que aparecem no texto, não inferências
- "key_sentences" deve ser cópia exata de frases do texto (sem parafrasear)
- Se o texto não tratar de TEA/autismo, retorne entities=[] e key_sentences=[]

FORMATO DE SAÍDA (exemplo):
{{
  "title": "Diagnóstico precoce do autismo",
  "date": "2024-03-15",
  "language": "pt",
  "source_type": "academic",
  "summary": "Artigo sobre critérios diagnósticos do TEA segundo o DSM-5.",
  "entities": ["autismo", "DSM-5", "diagnóstico precoce", "TEA"],
  "key_sentences": [
    "O diagnóstico precoce do autismo permite intervenção mais eficaz.",
    "Os critérios do DSM-5 incluem déficits na comunicação social."
  ]
}}
"""


def _clean_html(html: str, max_chars: int = 4000) -> str:
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return html[:max_chars]

    for tag in soup(["script", "style", "nav", "header", "footer",
                     "aside", "form", "noscript", "svg", "iframe"]):
        tag.decompose()

    parts = []
    title = soup.find("title")
    if title:
        parts.append(title.get_text(strip=True))

    for tag in soup.find_all(["h1", "h2", "h3", "p", "li", "td", "blockquote"]):
        t = tag.get_text(separator=" ", strip=True)
        if len(t) > 15:
            parts.append(t)

    text = " ".join(parts)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


class LLMStructuredExtractor:
    """
    Extrai informações estruturadas de páginas HTML usando LLM.

    Retorna um StructuredRecord com campos extraídos pelo modelo:
    título, data, idioma, tipo de fonte, resumo, entidades TEA,
    sentenças-chave — com semântica superior ao extrator heurístico.

    Provedores: gemini, ollama, deepseek_api.

    Uso:
        extractor = LLMStructuredExtractor(provider="gemini")
        record = extractor.extract(html, url, score_url=0.8, decision_url="ACCEPT")
    """

    def __init__(
        self,
        provider: str = "gemini",
        model_name: str = "models/gemini-2.5-flash-lite",
        base_url: Optional[str] = None,
        temperature: float = 0.1,
        timeout_s: int = 120,
    ) -> None:
        self.provider = provider.strip().lower()
        self.model_name = model_name
        self.base_url = base_url
        self.temperature = temperature
        self.timeout_s = timeout_s

        self._genai_client: Any = None
        self._openai_client: Any = None
        self._enabled = False

        self._init()

    # ------------------------------------------------------------------
    def _init(self) -> None:
        if self.provider == "gemini":
            if _genai is None:
                print("[LLM-EXT] google.genai não disponível.")
                return
            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                print("[LLM-EXT] GEMINI_API_KEY não definido.")
                return
            try:
                self._genai_client = _genai.Client(api_key=api_key)
                self._enabled = True
                print(f"[LLM-EXT] Inicializado: gemini / {self.model_name}")
            except Exception as e:
                print(f"[LLM-EXT] Erro Gemini: {e}")

        elif self.provider == "ollama":
            self.base_url = (self.base_url or "http://localhost:11434").rstrip("/")
            self._enabled = True
            print(f"[LLM-EXT] Inicializado: ollama / {self.model_name}")

        elif self.provider == "deepseek_api":
            api_key = os.getenv("DEEPSEEK_API_KEY")
            if not api_key:
                print("[LLM-EXT] DEEPSEEK_API_KEY não definido.")
                return
            try:
                from openai import OpenAI  # type: ignore
                self._openai_client = OpenAI(
                    api_key=api_key,
                    base_url=self.base_url or "https://api.deepseek.com",
                    timeout=self.timeout_s,
                )
                self._enabled = True
                print(f"[LLM-EXT] Inicializado: deepseek_api / {self.model_name}")
            except Exception as e:
                print(f"[LLM-EXT] Erro DeepSeek: {e}")
        else:
            print(f"[LLM-EXT] Provedor não suportado: {self.provider!r}")

    # ------------------------------------------------------------------
    def extract(
        self,
        html: str,
        url: str,
        depth: int = 0,
        score_url: float = 0.0,
        decision_url: str = "N/A",
        score_page: float = 0.0,
        decision_page: str = "N/A",
    ) -> Optional[StructuredRecord]:
        """
        Extrai um StructuredRecord do HTML usando LLM.
        Retorna None se o extrator não estiver habilitado ou se o HTML estiver vazio.
        """
        if not self._enabled or not html or not html.strip():
            return None

        content = _clean_html(html)
        if not content.strip():
            return None

        prompt = _EXTRACTION_PROMPT.format(
            url=url,
            content=content,
        ).strip()

        raw = self._call(prompt)
        if not raw:
            return None

        parsed = self._parse_json(raw)
        if parsed is None:
            return None

        # Constrói o StructuredRecord a partir da resposta do LLM
        title = str(parsed.get("title") or "").strip()[:200]
        if not title:
            title = urlparse(url).path or url

        date = parsed.get("date")
        if date and not re.match(r"\d{4}-\d{2}-\d{2}", str(date)):
            date = None

        language = str(parsed.get("language") or "pt").lower()
        if language not in ("pt", "en"):
            language = "pt"

        source_type = str(parsed.get("source_type") or "general").lower()
        if source_type not in ("academic", "government", "ngo", "news", "general"):
            source_type = "general"

        summary = str(parsed.get("summary") or "").strip()

        entities: List[str] = [
            str(e).strip().lower()
            for e in parsed.get("entities", [])
            if str(e).strip()
        ]

        key_sentences: List[str] = [
            str(s).strip()
            for s in parsed.get("key_sentences", [])
            if str(s).strip()
        ]

        # main_text e excerpt vêm do conteúdo limpo (não do LLM)
        excerpt = (summary or content[:300]).replace("\n", " ").strip()
        main_text = content[:5000]

        return StructuredRecord(
            url=url,
            title=title,
            date=date,
            language=language,
            source_type=source_type,
            excerpt=excerpt,
            main_text=main_text,
            ontology_entities=entities,
            key_sentences=key_sentences,
            score_url=score_url,
            score_page=score_page,
            decision_url=decision_url,
            decision_page=decision_page,
            crawl_depth=depth,
            indexed_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

    # ------------------------------------------------------------------
    def _call(self, prompt: str) -> Optional[str]:
        if self.provider == "gemini":
            return self._call_gemini(prompt)
        if self.provider == "ollama":
            return self._call_ollama(prompt)
        if self.provider == "deepseek_api":
            return self._call_deepseek(prompt)
        return None

    def _call_gemini(self, prompt: str) -> Optional[str]:
        try:
            config = _genai_types.GenerateContentConfig(
                temperature=self.temperature,
                max_output_tokens=1024,
                response_mime_type="application/json",
                thinking_config=_genai_types.ThinkingConfig(thinking_budget=0),
            )
            resp = self._genai_client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
            text = getattr(resp, "text", None)
            if not text and hasattr(resp, "candidates"):
                parts = resp.candidates[0].content.parts
                text = "\n".join(getattr(p, "text", "") for p in parts)
            return text
        except Exception as e:
            print(f"[LLM-EXT] Erro Gemini: {e}")
            return None

    def _call_ollama(self, prompt: str) -> Optional[str]:
        endpoint = f"{self.base_url}/api/chat"
        schema = {
            "type": "object",
            "properties": {
                "title":         {"type": "string"},
                "date":          {"type": ["string", "null"]},
                "language":      {"type": "string", "enum": ["pt", "en"]},
                "source_type":   {"type": "string",
                                  "enum": ["academic", "government", "ngo", "news", "general"]},
                "summary":       {"type": "string"},
                "entities":      {"type": "array", "items": {"type": "string"}},
                "key_sentences": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["title", "language", "source_type", "summary",
                         "entities", "key_sentences"],
        }
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": schema,
            "options": {"temperature": self.temperature, "num_predict": 1024},
        }
        try:
            resp = requests.post(endpoint, json=payload, timeout=self.timeout_s)
            resp.raise_for_status()
            return resp.json().get("message", {}).get("content")
        except Exception as e:
            print(f"[LLM-EXT] Erro Ollama: {e}")
            return None

    def _call_deepseek(self, prompt: str) -> Optional[str]:
        try:
            resp = self._openai_client.chat.completions.create(
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=1024,
                response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.choices[0].message.content
        except Exception as e:
            print(f"[LLM-EXT] Erro DeepSeek: {e}")
            return None

    def _parse_json(self, text: str) -> Optional[Dict[str, Any]]:
        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
        cleaned = re.sub(r"<think>.*?</think>", "", cleaned,
                         flags=re.DOTALL | re.IGNORECASE).strip()

        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass

        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass

        print(f"[LLM-EXT] Não foi possível parsear JSON: {cleaned[:200]}")
        return None
