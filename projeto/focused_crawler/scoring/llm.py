from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import requests

from ..telemetry import LLMCall, estimate_cost, estimate_cost_actual, estimate_cost_budget

try:
    from google import genai as _genai  # type: ignore
    from google.genai import types as _genai_types  # type: ignore
except Exception:
    _genai = None
    _genai_types = None

# Carrega variáveis de ambiente do arquivo .env, quando existir.
# Variáveis esperadas:
#   GEMINI_API_KEY ou GOOGLE_API_KEY
#   DEEPSEEK_API_KEY
try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass


def _is_timeout_error(e: Exception) -> bool:
    """
    Heurística independente de SDK para detectar timeout, sem depender de
    importar classes de exceção específicas de cada provedor (requests,
    openai, google.genai/httpx) — evita acoplamento frágil a versões de SDK.
    """
    name = type(e).__name__.lower()
    if "timeout" in name:
        return True
    return "timeout" in str(e).lower()


@dataclass
class LLMScorer:
    """
    Classificador LLM para decisão binária de relevância em focused crawler.

    Provedores suportados:
      - gemini: Gemini remoto via google.generativeai
      - ollama: modelo local via Ollama HTTP API
      - deepseek_api: DeepSeek remoto via API compatível com OpenAI

    Interface pública:
      score(url, anchor_text) -> (decision, detalhes_json)

    Decisões possíveis:
      - ACCEPT
      - REJECT
      - None (decisão nula) em caso de falha técnica ou resposta inválida.
        O estado técnico é sinalizado em detalhes["status"] ∈ {"COMPLETED","FAILED"}.
        Falha técnica NUNCA é convertida em REJECT.

    Observação metodológica:
      O LLM não usa score contínuo nem threshold. A decisão é binária.
    """

    domain: str
    representative_text: str
    model_name: str = "models/gemini-3.1-flash-lite"
    provider: str = "gemini"
    base_url: Optional[str] = None
    temperature: float = 0.0
    thinking: bool = False
    timeout_s: int = 600
    enabled: bool = False

    # Controles internos. O runner atual não precisa passar estes campos.
    max_output_tokens: int = 128
    ollama_num_predict: int = 64
    # Teto de contexto do Ollama. Default do servidor é 4096 tokens; elevamos
    # para 8192 para reduzir (não eliminar) a assimetria de janela de contexto
    # em relação a Gemini/DeepSeek, já que não há mais truncamento artificial
    # do texto da página (decisão de 2026-07-10 — ver NOTA_METODOLOGICA.md).
    # Páginas muito longas (>> 8192 tokens) ainda são truncadas SILENCIOSAMENTE
    # pelo runtime do Ollama — isso é um teto técnico real do provedor, não
    # uma escolha de recorte do pipeline, e deve ser reportado como limitação.
    # Valor maior aumenta a já alta latência de inferência em CPU.
    ollama_num_ctx: Optional[int] = 8192
    deepseek_retry_json_mode: bool = True

    # Coletor de telemetria (opcional). Injetado pelo runner.
    telemetry: Any = None

    _genai_client: Any = field(default=None, init=False, repr=False)
    _model: Any = field(default=None, init=False, repr=False)
    _client: Any = field(default=None, init=False, repr=False)
    _last_usage: Tuple[Optional[int], Optional[int]] = field(default=(None, None), init=False, repr=False)
    _last_retries: int = field(default=0, init=False, repr=False)
    _last_error_type: Optional[str] = field(default=None, init=False, repr=False)
    # Tokens de cache DeepSeek (E2E-1, item 9) — (cache_hit, cache_miss).
    _last_cache_tokens: Tuple[Optional[int], Optional[int]] = field(default=(None, None), init=False, repr=False)

    def __post_init__(self) -> None:
        self.provider = (self.provider or "gemini").strip().lower()

        if self.provider == "gemini":
            self._init_gemini()
        elif self.provider == "ollama":
            self._init_ollama()
        elif self.provider == "deepseek_api":
            self._init_deepseek_api()
        else:
            print(f"[AVISO LLM] Provedor LLM não suportado: {self.provider!r}")
            self.enabled = False

    # -------------------------------------------
    # Inicialização por provedor
    # -------------------------------------------
    def _init_gemini(self) -> None:
        if _genai is None:
            print("[AVISO LLM] google.genai não disponível; LLMScorer desativado.")
            self.enabled = False
            return

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print("[AVISO LLM] GEMINI_API_KEY/GOOGLE_API_KEY não definido; LLMScorer desativado.")
            self.enabled = False
            return

        try:
            self._genai_client = _genai.Client(api_key=api_key)
        except Exception as e:
            print(f"[AVISO LLM] Falha ao configurar Gemini: {e}")
            self.enabled = False
            return

        self.enabled = True
        print(f"[INFO LLM] LLMScorer inicializado: provider=gemini, model={self.model_name}")

    def _init_ollama(self) -> None:
        self.base_url = (self.base_url or "http://localhost:11434").rstrip("/")
        self.enabled = True
        print(
            f"[INFO LLM] LLMScorer inicializado: "
            f"provider=ollama, model={self.model_name}, base_url={self.base_url}"
        )

    def _init_deepseek_api(self) -> None:
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            print("[AVISO LLM] DEEPSEEK_API_KEY não definido; LLMScorer desativado.")
            self.enabled = False
            return

        try:
            from openai import OpenAI  # type: ignore

            self.base_url = self.base_url or "https://api.deepseek.com"
            self._client = OpenAI(
                api_key=api_key,
                base_url=self.base_url,
                timeout=self.timeout_s,
            )
        except Exception as e:
            print(f"[AVISO LLM] Falha ao configurar cliente DeepSeek API: {e}")
            self.enabled = False
            return

        self.enabled = True
        print(
            f"[INFO LLM] LLMScorer inicializado: "
            f"provider=deepseek_api, model={self.model_name}, base_url={self.base_url}"
        )

    # -------------------------------------------
    # Prompt
    # -------------------------------------------
    def _system_prompt(self) -> str:
        return (
            "Você é um classificador binário de relevância temática para um focused crawler. "
            "Responda exclusivamente em json válido, sem markdown, sem explicações, "
            "sem comentários e sem texto adicional. "
            "Formato obrigatório do json: {\"decision\":\"ACCEPT\"} ou {\"decision\":\"REJECT\"}. "
            "Não inclua campos adicionais."
        )

    def _build_page_prompt(self, url: str, text_excerpt: str) -> str:
        rep = self.representative_text.strip()
        # Sem truncamento aqui: a representação enviada é a mesma para todas
        # as abordagens (decisão de 2026-07-10 — ver NOTA_METODOLOGICA.md).
        # O teto técnico real de cada provedor (ex.: num_ctx do Ollama) é
        # documentado separadamente, não decidido silenciosamente aqui.
        excerpt = text_excerpt.strip()

        prompt = f"""
DOMÍNIO DE INTERESSE:
\"\"\"{self.domain}\"\"\"

TEXTO REPRESENTATIVO DO DOMÍNIO:
O texto abaixo caracteriza o vocabulário, os temas e os conceitos do domínio.
Ele serve como referência para comparação, mas NÃO é o conteúdo que deve ser classificado.
\"\"\"{rep}\"\"\"

O TEXTO ABAIXO foi extraído de uma página real.
Ele pode tratar do domínio de interesse ou de um assunto totalmente diferente.

Avalie somente o conteúdo textual extraído da página.
Use o texto representativo apenas como referência para entender o domínio.

URL DA PÁGINA:
\"\"\"{url}\"\"\"

CONTEÚDO EXTRAÍDO DA PÁGINA:
\"\"\"{excerpt}\"\"\"

CRITÉRIO:
- Use ACCEPT somente se o conteúdo extraído da página tratar de forma substantiva do domínio descrito pelo texto representativo.
- Use ACCEPT se o conteúdo extraído definir, explicar, discutir, relatar, orientar ou apresentar informação, pesquisa, notícia, serviço, direito, intervenção ou experiência relacionada ao domínio.
- Use REJECT se o conteúdo extraído tratar de assunto predominantemente diferente do domínio.
- Use REJECT se houver apenas menção incidental, superficial ou isolada a termos do domínio.
- Use REJECT se for página de navegação, busca, tag, índice, lista de links, login, publicidade ou conteúdo sem informação própria substancial.
- A simples ocorrência de palavras semelhantes às do texto representativo NÃO é suficiente para ACCEPT.

PERGUNTA DECISIVA:
O conteúdo extraído da página, avaliado em comparação com o texto representativo, trata do domínio de interesse de forma substantiva?

SAÍDA:
Responda exclusivamente em JSON válido:
{{"decision":"ACCEPT"}} ou {{"decision":"REJECT"}}
"""
        return prompt.strip()

    def _build_prompt(
        self,
        url: str,
        anchor_text: Optional[str] = None,
        link_title: str = "",
        surrounding_text: str = "",
        source_title: str = "",
    ) -> str:
        rep = self.representative_text.strip()

        prompt = f"""
DOMÍNIO DE INTERESSE:
\"\"\"{self.domain}\"\"\"

TEXTO REPRESENTATIVO DO DOMÍNIO:
O texto abaixo caracteriza o vocabulário, os temas e os conceitos do domínio.
Ele serve como referência para avaliar se a URL candidata parece promissora.
Ele NÃO é o conteúdo da página de destino.
\"\"\"{rep}\"\"\"

Os indícios abaixo pertencem a uma URL candidata que ainda não foi baixada.
Avalie apenas os indícios disponíveis: URL, texto âncora, título do link, contexto do link e título da página de origem.

URL CANDIDATA:
\"\"\"{url}\"\"\"

TEXTO ÂNCORA:
\"\"\"{(anchor_text or '').strip()}\"\"\"

TÍTULO DO LINK:
\"\"\"{(link_title or '').strip()}\"\"\"

CONTEXTO DO LINK:
\"\"\"{(surrounding_text or '').strip()}\"\"\"

TÍTULO DA PÁGINA DE ORIGEM:
\"\"\"{(source_title or '').strip()}\"\"\"

CRITÉRIO:
- Use ACCEPT se os indícios disponíveis sugerirem relação concreta com o domínio descrito pelo texto representativo.
- Use ACCEPT quando a URL parecer promissora para download e análise posterior.
- Use REJECT quando não houver indício concreto de relação com o domínio.
- Use REJECT se os indícios apontarem para assunto predominantemente diferente, página genérica, navegação, busca, índice, lista, publicidade, login ou conteúdo sem sinal temático relevante.
- A simples ocorrência isolada de uma palavra parecida com o domínio NÃO é suficiente.
- Esta é uma etapa pré-download, sensível a recall: diante de indício concreto, mesmo parcial, prefira ACCEPT para não interromper uma ramificação potencialmente relevante.

PERGUNTA DECISIVA:
Com base nos indícios disponíveis e no texto representativo como referência, esta URL candidata parece promissora para conter conteúdo substantivo sobre o domínio?

SAÍDA:
Responda exclusivamente em JSON válido:
{{"decision":"ACCEPT"}} ou {{"decision":"REJECT"}}
"""
        return prompt.strip()

    # -------------------------------------------
    # Chamadas aos provedores
    # -------------------------------------------
    def _call_gemini(self, prompt: str) -> Optional[str]:
        if self._genai_client is None:
            print("[AVISO LLM] Cliente Gemini não inicializado.")
            return None
        try:
            # Thinking desabilitado: desnecessário para classificação binária
            # e consome tokens do budget antes da resposta JSON.
            thinking_config = _genai_types.ThinkingConfig(thinking_budget=0)
            config = _genai_types.GenerateContentConfig(
                temperature=self.temperature,
                max_output_tokens=256,
                response_mime_type="application/json",
                system_instruction=self._system_prompt(),
                thinking_config=thinking_config,
                # Timeout explícito (ms) via http_options: sem isto, o SDK
                # google.genai usava seu próprio default HTTP interno, não
                # self.timeout_s — única assimetria real entre os 3 providers
                # LLM (Ollama/DeepSeek já respeitavam timeout_s). Corrigido
                # 2026-07-11 — ver NOTA_METODOLOGICA.md.
                http_options=_genai_types.HttpOptions(timeout=int(self.timeout_s * 1000)),
            )
            resp = self._genai_client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
        except Exception as e:
            self._last_error_type = "timeout" if _is_timeout_error(e) else "error"
            print(f"[AVISO LLM] Erro ao chamar Gemini: {e}")
            return None

        um = getattr(resp, "usage_metadata", None)
        if um is not None:
            self._last_usage = (getattr(um, "prompt_token_count", None),
                                getattr(um, "candidates_token_count", None))
        return self._extract_text_from_gemini_response(resp)

    def _call_ollama(self, prompt: str) -> Optional[str]:
        endpoint = f"{(self.base_url or 'http://localhost:11434').rstrip('/')}/api/chat"

        options: Dict[str, Any] = {
            "temperature": self.temperature,
            "num_predict": self.ollama_num_predict,
        }
        if self.ollama_num_ctx is not None:
            options["num_ctx"] = self.ollama_num_ctx

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "think": bool(self.thinking),
            "format": {
                "type": "object",
                "properties": {
                    "decision": {
                        "type": "string",
                        "enum": ["ACCEPT", "REJECT"],
                    }
                },
                "required": ["decision"],
                "additionalProperties": False,
            },
            "options": options,
        }

        try:
            resp = requests.post(endpoint, json=payload, timeout=self.timeout_s)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            self._last_error_type = "timeout" if _is_timeout_error(e) else "error"
            print(f"[AVISO LLM] Erro ao chamar Ollama em {endpoint}: {e}")
            return None

        # Ollama reporta contagem de tokens (prompt_eval_count / eval_count).
        self._last_usage = (data.get("prompt_eval_count"), data.get("eval_count"))

        message = data.get("message") or {}
        text = message.get("content")
        if not text:
            print(f"[AVISO LLM] Resposta vazia ou inesperada do Ollama: {data}")
            return None
        return str(text)

    def _deepseek_extra_body(self) -> Dict[str, Any]:
        # Na API atual da DeepSeek, o modo thinking é controlado por extra_body.
        # Para classificação binária, o padrão aqui é disabled, salvo se o runner
        # ou o usuário informar thinking=True.
        return {
            "thinking": {
                "type": "enabled" if self.thinking else "disabled"
            }
        }

    def _deepseek_create(self, messages: list[dict[str, str]], use_json_mode: bool) -> Any:
        if self._client is None:
            raise RuntimeError("Cliente DeepSeek API não inicializado.")

        kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
            "messages": messages,
            "extra_body": self._deepseek_extra_body(),
        }

        # JSON mode pode retornar conteúdo vazio ocasionalmente na DeepSeek.
        # Por isso, a chamada principal não usa JSON mode; ele fica como fallback.
        if use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            return self._client.chat.completions.create(**kwargs)
        except TypeError:
            # Fallback para SDKs que não aceitam extra_body.
            kwargs.pop("extra_body", None)
            return self._client.chat.completions.create(**kwargs)

    def _call_deepseek_api(self, prompt: str) -> Optional[str]:
        if self._client is None:
            print("[AVISO LLM] Cliente DeepSeek API não inicializado.")
            return None

        messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": prompt},
        ]

        # 1ª tentativa: sem response_format para evitar o problema observado de
        # conteúdo vazio com JSON mode.
        text = self._call_deepseek_once(messages, use_json_mode=False)
        if text and self._parse_decision_json(text)[0] != "N/A":
            return text

        # 2ª tentativa opcional: com response_format=json_object, pois a API
        # documenta esse modo e ele pode funcionar em alguns cenários.
        if self.deepseek_retry_json_mode:
            print("[AVISO LLM] DeepSeek sem JSON válido na primeira tentativa; tentando JSON mode.")
            text_retry = self._call_deepseek_once(messages, use_json_mode=True)
            if text_retry:
                return text_retry

        return text

    def _call_deepseek_once(self, messages: list[dict[str, str]], use_json_mode: bool) -> Optional[str]:
        try:
            resp = self._deepseek_create(messages, use_json_mode=use_json_mode)
        except Exception as e:
            if self._is_insufficient_balance_error(e):
                print("[AVISO LLM] DeepSeek API retornou 402 Insufficient Balance. LLMScorer será desativado nesta execução.")
                self.enabled = False
                return None
            self._last_error_type = "timeout" if _is_timeout_error(e) else "error"
            print(f"[AVISO LLM] Erro ao chamar DeepSeek API: {e}")
            return None

        usage = getattr(resp, "usage", None)
        if usage is not None:
            self._last_usage = (getattr(usage, "prompt_tokens", None),
                                getattr(usage, "completion_tokens", None))
            # Campos específicos DeepSeek (fora do schema base OpenAI); ausentes
            # em outras respostas -> None (nada é inventado).
            self._last_cache_tokens = (getattr(usage, "prompt_cache_hit_tokens", None),
                                       getattr(usage, "prompt_cache_miss_tokens", None))

        try:
            choice = resp.choices[0]
            msg = choice.message
            content = getattr(msg, "content", None) or ""
            finish_reason = getattr(choice, "finish_reason", None)
        except Exception:
            print(f"[AVISO LLM] Resposta inesperada da DeepSeek API: {resp}")
            return None

        if not str(content).strip():
            print(f"[AVISO LLM] DeepSeek retornou conteúdo vazio. finish_reason={finish_reason}")
            return None

        return str(content)

    def _is_insufficient_balance_error(self, e: Exception) -> bool:
        status_code = getattr(e, "status_code", None)
        text = str(e).lower()
        return status_code == 402 or "insufficient balance" in text

    # -------------------------------------------
    # Utilitários de extração e parse
    # -------------------------------------------
    def _extract_text_from_gemini_response(self, resp: Any) -> Optional[str]:
        """Extrai texto da resposta do Gemini (google.genai)."""
        # google.genai: resp.text é o atalho direto
        text = getattr(resp, "text", None)
        if text:
            return str(text)

        # Fallback: percorre candidates/parts
        if hasattr(resp, "candidates"):
            try:
                cand = resp.candidates[0]
                content = getattr(cand, "content", None)
                if content:
                    parts = getattr(content, "parts", [])
                    texts = [getattr(p, "text", "") for p in parts if getattr(p, "text", "")]
                    joined = "\n".join(texts)
                    if joined:
                        return joined
            except Exception:
                pass

        return None

    def _clean_model_text(self, text: str) -> str:
        """
        Remove ruídos comuns, incluindo blocos <think>...</think> que podem
        aparecer em modelos de raciocínio.
        """
        cleaned = (text or "").strip()
        cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE).strip()
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
        return cleaned

    def _parse_decision_json(self, text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Localiza o JSON na saída e extrai a decisão."""
        cleaned = self._clean_model_text(text)

        obj: Optional[Dict[str, Any]] = None

        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                obj = parsed
        except Exception:
            obj = None

        if obj is None:
            # Fallback: pega o primeiro objeto JSON encontrado no texto.
            m = re.search(r"\{.*?\}", cleaned, re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                    if isinstance(parsed, dict):
                        obj = parsed
                except Exception as e:
                    print(f"[AVISO LLM] Erro ao fazer parse do JSON do LLM: {e}")
                    obj = None

        if obj is None:
            # Fallback controlado para respostas textuais simples.
            upper = cleaned.upper()
            has_accept = "ACCEPT" in upper
            has_reject = "REJECT" in upper
            if has_accept and not has_reject:
                obj = {"decision": "ACCEPT", "_parsed_from_text": True}
            elif has_reject and not has_accept:
                obj = {"decision": "REJECT", "_parsed_from_text": True}
            else:
                print("[AVISO LLM] Não foi possível localizar JSON na resposta do modelo.")
                return "N/A", None

        decision_raw = str(obj.get("decision", "")).strip().upper()
        if decision_raw not in ("ACCEPT", "REJECT"):
            print(f"[AVISO LLM] Decisão inválida retornada pelo LLM: {decision_raw!r}")
            return "N/A", obj

        obj["decision"] = decision_raw
        return decision_raw, obj

    # -------------------------------------------
    # Despacho + telemetria
    # -------------------------------------------
    def _dispatch(self, prompt: str) -> Optional[str]:
        """Roteia o prompt ao provedor configurado."""
        if self.provider == "gemini":
            return self._call_gemini(prompt)
        if self.provider == "ollama":
            return self._call_ollama(prompt)
        if self.provider == "deepseek_api":
            return self._call_deepseek_api(prompt)
        print(f"[AVISO LLM] Provedor LLM não suportado: {self.provider!r}")
        return None

    def _record_call(self, stage: str, status: str, latency_ms: float,
                     url: Optional[str] = None) -> Optional[float]:
        """Registra a chamada no coletor de telemetria. Retorna o custo estimado."""
        inp, out = self._last_usage
        cache_hit, cache_miss = self._last_cache_tokens
        cost = estimate_cost(self.provider, self.model_name, inp, out)
        # E2E-6: acumuladores dedicados (tarifa oficial DeepSeek, cache-aware)
        # — ver focused_crawler/telemetry.py para a semântica exata de cada um.
        cost_actual = estimate_cost_actual(self.provider, self.model_name,
                                            cache_hit, cache_miss, out)
        cost_budget = estimate_cost_budget(self.provider, self.model_name,
                                            inp, cache_hit, cache_miss, out)
        if self.telemetry is not None:
            self.telemetry.record(LLMCall(
                stage=stage, provider=self.provider, model=self.model_name,
                latency_ms=int(latency_ms), input_tokens=inp, output_tokens=out,
                retries=self._last_retries, estimated_cost=cost, status=status,
                cache_hit_tokens=cache_hit, cache_miss_tokens=cache_miss,
                url=url,
                estimated_cost_actual=cost_actual, estimated_cost_budget=cost_budget,
            ))
        return cost

    def _run_call(
        self, prompt: str, stage: str, url: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[str], Dict[str, Any]]:
        """
        Executa uma chamada instrumentada. Retorna (decision, raw_text, meta)
        onde meta tem status/cost/tokens/latency. decision ∈ {ACCEPT,REJECT,None}.

        url (opcional): repassado apenas para telemetria (LLMCall.url — E2E-1B,
        item 4), permitindo juntar llm_calls_<rid>.jsonl a decisions_<rid>.csv
        pela mesma URL sem alterar prompt/parsing/decisão.
        """
        self._last_usage = (None, None)
        self._last_retries = 0
        self._last_error_type = None
        self._last_cache_tokens = (None, None)
        t0 = time.perf_counter()
        text = self._dispatch(prompt)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if not text:
            cost = self._record_call(stage, "FAILED", latency_ms, url)
            # reason="llm_timeout" quando a falha foi por timeout (detectado em
            # _is_timeout_error nos 3 providers) — permite contabilizar timeout
            # separadamente na análise operacional (technical_failure_breakdown),
            # em vez de colapsar em "resposta_vazia" genérico. Nunca vira REJECT.
            reason = "llm_timeout" if self._last_error_type == "timeout" else "resposta_vazia"
            return None, None, {"status": "FAILED", "reason": reason,
                                "cost": cost, "latency_ms": int(latency_ms)}

        decision, _obj = self._parse_decision_json(text)
        status = "COMPLETED" if decision in ("ACCEPT", "REJECT") else "FAILED"
        cost = self._record_call(stage, status, latency_ms, url)
        meta = {
            "status": status, "cost": cost, "latency_ms": int(latency_ms),
            "input_tokens": self._last_usage[0], "output_tokens": self._last_usage[1],
            "_provider": self.provider, "_model": self.model_name,
        }
        if status == "FAILED":
            meta["reason"] = "decisao_invalida"
            meta["_raw_response"] = text
            return None, text, meta
        return decision, text, meta

    # -------------------------------------------
    # Interface pública
    # -------------------------------------------
    def score_page(
        self,
        text_excerpt: str,
        url: str = "",
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """
        Classifica o conteúdo de uma página baixada.
        Retorna (decision, detalhes), mesmo contrato de score().
        Falha técnica devolve (None, {"status": "FAILED", ...}), nunca REJECT.
        """
        if not self.enabled:
            return None, {"status": "FAILED", "reason": "scorer_disabled"}

        prompt = self._build_page_prompt(url, text_excerpt)
        decision, _text, meta = self._run_call(prompt, stage="post", url=url)
        meta["_source"] = "page_content"
        return decision, meta

    def score(
        self,
        url: str,
        anchor_text: Optional[str] = None,
        link_title: str = "",
        surrounding_text: str = "",
        source_title: str = "",
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """
        Retorna (decision, detalhes_json), onde:

          - decision ∈ {"ACCEPT", "REJECT"} em caso de sucesso
          - decision == None em caso de erro/falha no LLM (status="FAILED")
          - detalhes_json contém status, custo, tokens e latência

        Sinais de contexto (âncora, título do link, texto ao redor, título da
        página de origem) são usados quando disponíveis (URLs descobertas).
        """
        if not self.enabled:
            return None, {"status": "FAILED", "reason": "scorer_disabled"}

        prompt = self._build_prompt(
            url, anchor_text, link_title, surrounding_text, source_title
        )
        decision, _text, meta = self._run_call(prompt, stage="pre", url=url)
        return decision, meta
