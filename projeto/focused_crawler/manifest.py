"""
Manifest/proveniência da execução end-to-end via crawl_massive.py — E2E-1, item 7.

Diferente de focused_crawler.provenance (usado por run_experiments.py, que
assume UM provider/modelo/texto representativo por execução), este módulo
registra explicitamente a configuração de DOIS classificadores independentes
(URL/pré-download e Página/pós-download), como exigido pela especificação
congelada. Reusa as funções de hash já existentes em provenance.py — não
duplica a lógica de SHA-256.

Este módulo NÃO decide parâmetros nem altera nenhum comportamento do
pipeline: apenas registra, após a execução, os valores efetivamente
resolvidos (argparse já processado), não apenas defaults teóricos.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

from . import provenance as _prov

# Módulos que integram diretamente o pipeline de execução end-to-end
# (E2E-1B, item 5). Caminhos relativos à raiz do repositório. Lista fechada e
# explícita (não descoberta automática) — mudar o QUE entra aqui é uma
# decisão consciente, não um efeito colateral de reorganizar o código.
_PIPELINE_CODE_FILES = [
    "runner.py",
    "crawl_massive.py",
    "focused_crawler/scoring/llm.py",
    "focused_crawler/scoring/page_classifier.py",
    "focused_crawler/scoring/ontology_graph.py",
    "focused_crawler/scoring/embedding.py",
    "focused_crawler/downloader.py",
    "focused_crawler/discovery.py",
    "focused_crawler/textproc.py",
    "focused_crawler/checkpoint.py",
    "focused_crawler/politeness.py",
    "focused_crawler/telemetry.py",
    "focused_crawler/manifest.py",
    "focused_crawler/provenance.py",
    # E2E-6-hardening: lacuna de cobertura corrigida — os extratores
    # estruturados formam diretamente o corpus persistido (structured_
    # <rid>.jsonl) e nunca estiveram cobertos pelo snapshot antes desta
    # rodada (achado durante a correção do truncamento de main_text).
    "focused_crawler/extraction/extractor.py",
    "focused_crawler/extraction/llm_extractor.py",
]


def _safe_git_commit(repo_dir: Path) -> Optional[str]:
    """SHA do commit atual, se repo_dir for um repositório Git. None caso contrário."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir), capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def _safe_package_version(name: str) -> Optional[str]:
    try:
        import importlib.metadata as md
        return md.version(name)
    except Exception:
        return None


def _safe_input_hash(path: Optional[str]) -> Optional[Dict[str, Any]]:
    """Wrapper não-fatal de provenance.hash_input — None se o arquivo não existir."""
    if not path:
        return None
    try:
        return _prov.hash_input(path)
    except FileNotFoundError:
        return {"path": path, "error": "arquivo_nao_encontrado"}


def _build_code_snapshot(repo_dir: Path) -> Dict[str, Any]:
    """
    SHA-256 de cada módulo do pipeline (E2E-1B, item 5), mais um hash
    agregado determinístico (code_snapshot_sha256) calculado sobre a lista
    ORDENADA de (caminho, hash) — muda se QUALQUER um desses arquivos mudar,
    servindo como identificador único da versão do código executada, na
    ausência de um repositório Git (.git inexistente neste projeto).
    Não copia nem inclui código-fonte, apenas caminho relativo + SHA-256.
    """
    files = []
    for rel in sorted(_PIPELINE_CODE_FILES):
        p = repo_dir / rel
        if p.exists():
            files.append({"path": rel, "sha256": _prov.sha256_file(p)})
        else:
            files.append({"path": rel, "sha256": None, "error": "arquivo_nao_encontrado"})
    payload = json.dumps(files, sort_keys=True, ensure_ascii=False)
    snapshot_sha256 = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return {"code_files": files, "code_snapshot_sha256": snapshot_sha256}


_SECRET_KEY_PATTERN = re.compile(r"\b(sk-|sess-)[A-Za-z0-9_-]{8,}\b")


def sanitize_exception(exc: BaseException, max_len: int = 500) -> Dict[str, str]:
    """
    Representação segura de uma exceção para o manifest (E2E-1B, item 3,
    status=FAILED) — NUNCA inclui secrets/API keys. Trunca a mensagem e
    redige padrões que se parecem com chaves de API (prefixo sk-/sess-) e,
    defensivamente, o valor literal de DEEPSEEK_API_KEY/GEMINI_API_KEY/
    GOOGLE_API_KEY se estiver presente no ambiente e aparecer na mensagem
    (ex.: erro de autenticação do SDK que ecoa a chave usada).
    """
    msg = str(exc)[:max_len]
    msg = _SECRET_KEY_PATTERN.sub("***REDACTED***", msg)
    for env_var in ("DEEPSEEK_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.getenv(env_var)
        if val:
            msg = msg.replace(val, "***REDACTED***")
    return {"type": type(exc).__name__, "message": msg}


def build_crawl_manifest(
    *,
    run_id: Any,
    entrypoint: str,
    cli_args: Dict[str, Any],
    seeds_path: str,
    url_provider: str,
    url_model: str,
    url_rep_file: Optional[str],
    page_provider: Optional[str],
    page_model: Optional[str],
    page_rep_file: Optional[str],
    expansion_policy: str,
    pdf_enabled: bool,
    language_filter: Optional[str],
    max_urls: int,
    expand_depth: int,
    max_links_per_page: int,
    max_runtime_min: float,
    max_api_cost_usd: Optional[float] = None,
    http_timeout_s: float,
    llm_timeout_s: int,
    http_retries: int,
    llm_retries_note: str,
    per_domain_delay_s: float,
    global_delay_s: float,
    robots_enabled: bool,
    robots_block_on_error: bool,
    output_dir: str,
    started_at: str,
    finished_at: Optional[str] = None,
    execution_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Monta o dicionário de manifest/proveniência de uma execução crawl_massive.py."""
    repo_dir = Path(__file__).resolve().parent.parent

    page_shares_url_scorer = not bool(page_rep_file)

    return {
        "run_id": run_id,
        "entrypoint": entrypoint,
        "started_at": started_at,
        "finished_at": finished_at,
        "cli_args_resolved": cli_args,
        "seeds": {"path": seeds_path, "hash": _safe_input_hash(seeds_path)},
        "url_classifier": {
            "stage": "pre_download",
            "provider": url_provider,
            "model": url_model,
            "representative_text": {
                "path": url_rep_file,
                "hash": _safe_input_hash(url_rep_file),
            },
        },
        "page_classifier": {
            "stage": "post_download",
            "provider": page_provider,
            "model": page_model,
            "shares_scorer_with_url": page_shares_url_scorer,
            "representative_text": (
                None if page_shares_url_scorer else {
                    "path": page_rep_file,
                    "hash": _safe_input_hash(page_rep_file),
                }
            ),
        },
        # Identificação determinística da versão do código (E2E-1B, item 5) —
        # substitui/complementa git_commit=null (projeto sem .git). Qualquer
        # alteração em qualquer módulo do pipeline (prompt, parsing, decisão,
        # downloader, discovery, checkpoint, etc.) muda code_snapshot_sha256.
        "code": _build_code_snapshot(repo_dir),
        "expansion_policy": expansion_policy,
        "pdf_enabled": pdf_enabled,
        "language_filter": language_filter,
        "limits": {
            "max_urls": max_urls,
            "expand_depth": expand_depth,
            "max_links_per_page": max_links_per_page,
            "max_runtime_min": max_runtime_min,
            "max_api_cost_usd": max_api_cost_usd,
        },
        # E2E-6 — orçamento financeiro como critério primário de parada.
        # Registrado explicitamente (não apenas em "limits") porque envolve
        # uma POLÍTICA de precificação (não só um número): qual tarifa, qual
        # tratamento de cache, com que referência temporal. None quando
        # max_api_cost_usd não foi configurado (execução sem orçamento
        # financeiro formal — max_urls/max_runtime continuam sendo os
        # critérios de parada).
        "cost_budget_policy": (
            {
                "max_api_cost_usd": max_api_cost_usd,
                "rates_source": "https://api-docs.deepseek.com/quick_start/pricing",
                "rates_ref_date": "2026-08-24",
                "rates_usd_per_million_tokens": {
                    "off_peak": {"cache_hit": 0.007, "cache_miss": 0.22, "output": 0.66},
                    "peak":     {"cache_hit": 0.014, "cache_miss": 0.44, "output": 1.32},
                },
                "budget_accumulator_uses": "peak",
                "cache_treatment": "real (cache_hit/cache_miss reportados pela API por "
                                   "chamada); 100% cache-miss apenas como fallback quando "
                                   "o split de cache não é reportado",
                "policy_rationale": (
                    "peak+cache-real domina o custo real em qualquer horário de "
                    "execução (peak-real >= off-peak-real sempre, e o split de cache "
                    "usado é o observado, não uma suposição) — o orçamento nunca "
                    "subestima o gasto real em dólares, sem ser tão conservador a "
                    "ponto de encerrar a exploração prematuramente (ver auditoria "
                    "financeira: peak+100%-miss chegaria a ~US$25,78 para 7500 "
                    "visitas, um bound extremo, não a política de orçamento)."
                ),
                "check_boundary": "entre visitas (nunca no meio de uma) — ver "
                                  "CrawlerPipeline._urls_allowed/_budget_used_now em runner.py",
                "stop_reason": "max_api_cost",
                "manifest_status_on_stop": "COMPLETED (conclusão planejada pelo orçamento)",
            } if max_api_cost_usd is not None else None
        ),
        "timeouts": {
            "http_timeout_s": http_timeout_s,
            "llm_timeout_s": llm_timeout_s,
            "note": "http_timeout_s é constante hardcoded (focused_crawler/downloader.py); "
                    "não há flag CLI. llm_timeout_s é o default de LLMScorer.timeout_s "
                    "(focused_crawler/scoring/llm.py); também sem flag CLI própria.",
        },
        "retries": {"http": http_retries, "llm": llm_retries_note},
        "politeness": {
            "per_domain_delay_s": per_domain_delay_s,
            "global_delay_s": global_delay_s,
            "robots_respected": robots_enabled,
            "robots_block_on_error": robots_block_on_error,
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "git_commit": _safe_git_commit(repo_dir),
            "packages": {
                "openai": _safe_package_version("openai"),
                "requests": _safe_package_version("requests"),
                "beautifulsoup4": _safe_package_version("beautifulsoup4"),
                "pypdf": _safe_package_version("pypdf"),
            },
        },
        "output_dir": output_dir,
        "execution_summary": execution_summary,
    }


def write_manifest(output_dir: str | Path, run_id: Any, manifest: Dict[str, Any]) -> Path:
    """
    Escreve manifest_<rid>.json de forma ATÔMICA (E2E-1B, item 3): arquivo
    temporário + os.replace(), mesmo padrão de focused_crawler.checkpoint —
    uma leitura concorrente (ou uma interrupção a meio da escrita) nunca vê
    um manifest parcialmente gravado/corrompido.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"manifest_{run_id}.json"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path
