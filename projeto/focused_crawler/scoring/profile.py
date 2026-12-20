from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, List, Optional

import requests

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


_PROMPT_TEMPLATE = """
Você é um especialista em recuperação de informação e processamento de linguagem natural
aplicado ao domínio do Transtorno do Espectro Autista (TEA).

Sua tarefa é gerar um **Perfil Semântico de Domínio** em português brasileiro.
Esse texto será usado como referência temática em um focused crawler para classificar
URLs e páginas web como relevantes ou irrelevantes para o domínio.

DOMÍNIO:
\"\"\"{domain}\"\"\"

CONCEITOS CENTRAIS DO DOMÍNIO (extraídos da ontologia):
{terms_block}

INSTRUÇÕES:
- Escreva um texto coeso e informativo com {min_words}–{max_words} palavras.
- Cubra os seguintes aspectos do domínio:
  1. Definição e características do TEA
  2. Diagnóstico (instrumentos, critérios DSM-5/CID-11)
  3. Intervenções e tratamentos (ABA, terapia ocupacional, fonoaudiologia etc.)
  4. Educação e inclusão (legislação, adaptação curricular, AEE)
  5. Políticas públicas e legislação brasileira (Lei 12.764, BPC etc.)
  6. Pesquisa científica e evidências
- Use terminologia técnica específica do domínio.
- Não numere os tópicos; escreva em prosa contínua.
- Não inclua títulos, cabeçalhos ou markdown.
- Responda apenas com o texto do perfil semântico, sem introdução nem conclusão explícitas.
"""


class SemanticProfileGenerator:
    """
    Gera automaticamente o Texto Representativo (Perfil Semântico) do domínio
    usando um LLM, a partir de palavras-chave e conceitos da ontologia.

    Provedores suportados: gemini, ollama, deepseek_api.

    Uso:
        gen = SemanticProfileGenerator(
            domain="Transtorno do Espectro Autista (TEA)",
            provider="gemini",
        )
        profile = gen.generate(ontology_terms=["ABA", "TEA", "diagnóstico"])
        gen.save(profile, "representativo.txt")
    """

    def __init__(
        self,
        domain: str,
        provider: str = "gemini",
        model_name: str = "models/gemini-2.5-flash-lite",
        base_url: Optional[str] = None,
        temperature: float = 0.4,
        min_words: int = 400,
        max_words: int = 600,
        timeout_s: int = 120,
    ) -> None:
        self.domain = domain
        self.provider = provider.strip().lower()
        self.model_name = model_name
        self.base_url = base_url
        self.temperature = temperature
        self.min_words = min_words
        self.max_words = max_words
        self.timeout_s = timeout_s

        self._genai_client: Any = None
        self._openai_client: Any = None
        self._enabled = False

        self._init()

    # ------------------------------------------------------------------
    # Inicialização
    # ------------------------------------------------------------------

    def _init(self) -> None:
        if self.provider == "gemini":
            self._init_gemini()
        elif self.provider == "ollama":
            self._enabled = True
            self.base_url = (self.base_url or "http://localhost:11434").rstrip("/")
        elif self.provider == "deepseek_api":
            self._init_deepseek()
        else:
            print(f"[PROFILE] Provedor não suportado: {self.provider!r}")

    def _init_gemini(self) -> None:
        if _genai is None:
            print("[PROFILE] google.genai não disponível.")
            return
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print("[PROFILE] GEMINI_API_KEY não definido.")
            return
        try:
            self._genai_client = _genai.Client(api_key=api_key)
            self._enabled = True
        except Exception as e:
            print(f"[PROFILE] Erro ao inicializar Gemini: {e}")

    def _init_deepseek(self) -> None:
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            print("[PROFILE] DEEPSEEK_API_KEY não definido.")
            return
        try:
            from openai import OpenAI  # type: ignore
            self._openai_client = OpenAI(
                api_key=api_key,
                base_url=self.base_url or "https://api.deepseek.com",
                timeout=self.timeout_s,
            )
            self._enabled = True
        except Exception as e:
            print(f"[PROFILE] Erro ao inicializar DeepSeek: {e}")

    # ------------------------------------------------------------------
    # Geração
    # ------------------------------------------------------------------

    def generate(
        self,
        ontology_terms: Optional[List[str]] = None,
    ) -> str:
        """
        Gera e retorna o texto do perfil semântico.
        ontology_terms — lista de conceitos extraídos da ontologia (opcional).
        """
        if not self._enabled:
            raise RuntimeError(
                "[PROFILE] Provedor LLM não inicializado. "
                "Verifique as variáveis de ambiente e a disponibilidade do serviço."
            )

        terms = ontology_terms or []
        if terms:
            terms_block = "\n".join(f"- {t}" for t in terms[:80])
        else:
            terms_block = "(nenhum termo adicional fornecido)"

        prompt = _PROMPT_TEMPLATE.format(
            domain=self.domain,
            terms_block=terms_block,
            min_words=self.min_words,
            max_words=self.max_words,
        ).strip()

        print(f"[PROFILE] Gerando perfil semântico via {self.provider} ({self.model_name})...")

        if self.provider == "gemini":
            text = self._call_gemini(prompt)
        elif self.provider == "ollama":
            text = self._call_ollama(prompt)
        elif self.provider == "deepseek_api":
            text = self._call_deepseek(prompt)
        else:
            raise RuntimeError(f"Provedor desconhecido: {self.provider!r}")

        if not text or not text.strip():
            raise RuntimeError("[PROFILE] LLM retornou texto vazio.")

        text = text.strip()
        wc = len(text.split())
        print(f"[PROFILE] Perfil gerado: {wc} palavras.")
        return text

    def generate_and_save(
        self,
        output_path: str | Path,
        ontology_terms: Optional[List[str]] = None,
        overwrite: bool = False,
    ) -> str:
        """
        Gera o perfil e salva em arquivo.
        Se o arquivo já existir e overwrite=False, lê e retorna o existente.
        """
        path = Path(output_path)
        if path.exists() and not overwrite:
            print(f"[PROFILE] Perfil existente carregado de {path}")
            return path.read_text(encoding="utf-8")

        profile = self.generate(ontology_terms=ontology_terms)
        path.write_text(profile, encoding="utf-8")
        print(f"[PROFILE] Perfil salvo em: {path}")
        return profile

    # ------------------------------------------------------------------
    # Persistência
    # ------------------------------------------------------------------

    @staticmethod
    def save(text: str, path: str | Path) -> None:
        Path(path).write_text(text.strip(), encoding="utf-8")
        print(f"[PROFILE] Perfil salvo em: {path}")

    # ------------------------------------------------------------------
    # Chamadas aos provedores
    # ------------------------------------------------------------------

    def _call_gemini(self, prompt: str) -> Optional[str]:
        try:
            config = _genai_types.GenerateContentConfig(
                temperature=self.temperature,
                max_output_tokens=1024,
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
            print(f"[PROFILE] Erro Gemini: {e}")
            return None

    def _call_ollama(self, prompt: str) -> Optional[str]:
        endpoint = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": self.temperature, "num_predict": 800},
        }
        try:
            resp = requests.post(endpoint, json=payload, timeout=self.timeout_s)
            resp.raise_for_status()
            return resp.json().get("message", {}).get("content")
        except Exception as e:
            print(f"[PROFILE] Erro Ollama: {e}")
            return None

    def _call_deepseek(self, prompt: str) -> Optional[str]:
        try:
            resp = self._openai_client.chat.completions.create(
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.choices[0].message.content
        except Exception as e:
            print(f"[PROFILE] Erro DeepSeek: {e}")
            return None
