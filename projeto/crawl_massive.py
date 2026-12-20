#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Coleta prolongada (dias) — entry point ISOLADO do experimento comparativo.

Executa UMA abordagem (a vencedora, definida após o gold) com politeness
(rate limiting + robots.txt), checkpoint/resume e parada por tempo/sinal.
Diretório e run_id próprios — NÃO compartilha artefatos com o experimento_04.

Reaproveita runner.build_pipeline (mesmos scorers/extração/telemetria) e ativa
os ganchos opt-in do CrawlerPipeline.

Exemplo (após escolher a abordagem vencedora — aqui ilustrado com embedding):
  python crawl_massive.py `
    --mode embedding --seeds seeds.txt `
    --domain "Transtorno do Espectro Autista (TEA)" `
    --rep-file representativo_google_scholar.txt `
    --emb-threshold <CALIBRADO> --page-threshold <CALIBRADO> `
    --max-urls 100000 --expand-depth 3 --max-links-per-page 15 `
    --per-domain-delay 1.5 --respect-robots `
    --checkpoint massive_state.json --checkpoint-every 200 --max-runtime-min 2880 `
    --output-dir coleta_massiva

  # retomar após interrupção (mesmo comando + --resume)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import runner
from focused_crawler import checkpoint as _ckpt
from focused_crawler import manifest as _manifest
from focused_crawler.politeness import RateLimiter, RobotsCache
from focused_crawler.repository import Repository


def _import_repository(output_dir: str, structured_jsonl: str | None) -> str | None:
    """
    Importa o corpus primário (structured_<rid>.jsonl) para o Repository
    SQLite operacional (repository.db, um único banco por output_dir,
    compartilhado entre execuções/resumes do mesmo diretório).

    Não introduz chamada LLM (só lê o JSONL já produzido por --extract).
    Idempotente: upsert por url (ver focused_crawler/repository/db.py) —
    reimportar o mesmo arquivo, inclusive após resume, não duplica registros.
    """
    if not structured_jsonl or not Path(structured_jsonl).exists():
        print("[REPO] Nenhum structured_<rid>.jsonl encontrado — repository.db não atualizado.")
        return None
    db_path = Path(output_dir) / "repository.db"
    try:
        with Repository(db_path) as repo:
            n = repo.import_jsonl(structured_jsonl, verbose=False)
        print(f"[REPO] repository.db atualizado: {db_path} ({n} registros importados de {Path(structured_jsonl).name})")
        return str(db_path)
    except Exception as exc:
        print(f"[REPO] Falha ao importar {structured_jsonl} em {db_path}: {exc}")
        return None


def _build_namespace(a: argparse.Namespace) -> argparse.Namespace:
    """Namespace compatível com runner.build_pipeline (preenche defaults).

    E2E-1 (item 1 e item 4): inclui page_rep_file (permite scorer de Página
    independente do de URL — ver runner.build_pipeline) e enable_pdf_text
    (BUG corrigido: este atributo era omitido aqui, mas classify_pages=True
    é sempre forçado abaixo, e runner.build_pipeline acessa a.enable_pdf_text
    incondicionalmente nesse caminho — resultava em AttributeError em
    qualquer invocação real de crawl_massive.py). PDF permanece desabilitado
    por padrão (enable_pdf_text=a.enable_pdf_text, default False na CLI).
    """
    return argparse.Namespace(
        mode=a.mode, owl=a.owl, pt_only=False, domain=a.domain,
        rep_file=a.rep_file, page_rep_file=a.page_rep_file,
        gen_profile=False, profile_out="representativo_gerado.txt",
        llm_provider=a.llm_provider, llm_model=a.llm_model, llm_base_url=None,
        emb_model=a.emb_model, emb_threshold=a.emb_threshold,
        threshold=a.threshold, classify_pages=True, page_threshold=a.page_threshold,
        extract=not a.no_extract, extract_llm=False,
        max_urls=a.max_urls, max_api_cost_usd=a.max_api_cost_usd,
        expand_depth=a.expand_depth,
        save_pages=a.save_pages, dry_run=False,
        expansion_policy=a.expansion_policy, max_links_per_page=a.max_links_per_page,
        language=a.language,
        enable_pdf_text=a.enable_pdf_text,
        output_dir=a.output_dir,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Coleta prolongada (isolada).")
    # Abordagem vencedora
    p.add_argument("--mode", choices=["ontology", "llm", "embedding"], required=True)
    p.add_argument("--seeds", required=True)
    p.add_argument("--domain", required=True)
    p.add_argument("--owl")
    p.add_argument("--rep-file")
    p.add_argument("--page-rep-file", default=None,
                   help="Texto representativo PRÓPRIO para o classificador de Página "
                        "(pós-download), independente do de URL (apenas --mode llm). "
                        "Se omitido, Página reusa o mesmo scorer/texto da URL "
                        "(comportamento pré-E2E-1). Ver runner.py --page-rep-file.")
    p.add_argument("--llm-provider", choices=["gemini", "ollama", "deepseek_api"], default="gemini")
    p.add_argument("--llm-model", default="models/gemini-2.5-flash-lite")
    p.add_argument("--emb-model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    p.add_argument("--threshold", type=float, default=0.28)
    p.add_argument("--emb-threshold", type=float, default=0.30)
    p.add_argument("--page-threshold", type=float, default=0.20)
    p.add_argument("--expansion-policy", choices=["hard", "observe_only", "tunnel"], default="observe_only")
    p.add_argument("--max-links-per-page", type=int, default=15)
    p.add_argument("--max-urls", type=int, default=100000,
                   help="Teto de URLs processadas (processed < max_urls). "
                        "Negativo (ex.: -1) = sem teto explícito (ilimitado) — nesse caso "
                        "use --max-api-cost-usd e/ou --max-runtime-min para controlar a "
                        "escala da execução. Default: 100000.")
    p.add_argument("--max-api-cost-usd", type=float, default=None,
                   help="Orçamento financeiro (USD) das chamadas LLM (URL+Página), "
                        "tarifa oficial PEAK do deepseek-v4-flash com split de cache real "
                        "quando disponível (política conservadora — ver "
                        "focused_crawler/telemetry.py, DEEPSEEK_OFFICIAL_RATES). Critério "
                        "de parada checado no limite ENTRE visitas (uma visita já iniciada "
                        "sempre é concluída por inteiro, mesmo que ultrapasse o teto — "
                        "overshoot máximo estrutural = custo de 1 visita). "
                        "stop_reason='max_api_cost' -> manifest COMPLETED (conclusão "
                        "planejada). Default: None (sem orçamento financeiro).")
    p.add_argument("--expand-depth", type=int, default=3,
                   help="Teto de profundidade de expansão (depth < expand_depth). "
                        "Negativo (ex.: -1) = sem teto explícito (ilimitado). Default: 3.")
    p.add_argument("--language", default=None,
                   help="Filtro de escopo por idioma (ex.: pt). Default: sem filtro "
                        "(não decidido nesta rodada — ver E2E-1 item 13).")
    p.add_argument("--save-pages", action="store_true")
    p.add_argument("--no-extract", action="store_true", help="Desliga extração estruturada.")
    p.add_argument("--enable-pdf-text", action="store_true",
                   help="Habilita extração/classificação de PDF textual (pypdf). "
                        "Default: DESABILITADO (mesma semântica de runner.py "
                        "--enable-pdf-text). NÃO habilitar nesta rodada (E2E-1).")
    p.add_argument("--output-dir", default="coleta_massiva")
    # Politeness + resiliência
    p.add_argument("--per-domain-delay", type=float, default=1.0,
                   help="Atraso mínimo por domínio (s). 0 desativa.")
    p.add_argument("--global-delay", type=float, default=0.0)
    p.add_argument("--respect-robots", action="store_true", help="Respeita robots.txt.")
    p.add_argument("--robots-block-on-error", action="store_true",
                   help="Bloqueia quando robots.txt não pode ser lido (default: permite).")
    p.add_argument("--checkpoint", help="Caminho do checkpoint JSON (ativa checkpoint/resume).")
    p.add_argument("--checkpoint-every", type=int, default=200)
    p.add_argument("--max-runtime-min", type=float, default=0.0, help="Tempo máx. (min). 0=sem limite.")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    # Componentes de politeness
    rate_limiter = (RateLimiter(per_domain_delay_s=a.per_domain_delay,
                                global_delay_s=a.global_delay)
                    if a.per_domain_delay or a.global_delay else None)
    robots = RobotsCache(allow_on_error=not a.robots_block_on_error) if a.respect_robots else None

    # Pipeline (reusa build_pipeline) + ganchos opt-in
    pipe = runner.build_pipeline(_build_namespace(a))
    pipe.rate_limiter = rate_limiter
    pipe.robots = robots
    pipe.checkpoint_path = a.checkpoint
    pipe.checkpoint_every = a.checkpoint_every
    pipe.max_runtime_s = a.max_runtime_min * 60.0
    pipe.resume = a.resume
    pipe.shutdown_check = _ckpt.shutdown_requested

    _ckpt.install_shutdown_handler()

    seeds = runner.read_seeds(Path(a.seeds))
    print(f"[MASSIVE] Iniciando coleta prolongada | modo={a.mode} | seeds={len(seeds)} | "
          f"robots={'on' if robots else 'off'} | delay={a.per_domain_delay}s | "
          f"checkpoint={'on' if a.checkpoint else 'off'} | resume={a.resume}")

    # ── Manifest/proveniência: ciclo de vida completo (E2E-1B, item 3) ─────
    # Resolvemos resuming/rid ANTES de pipe.run() (mesmo método que run()
    # usaria internamente — ver CrawlerPipeline._resolve_resume_and_rid) para
    # que o manifest exista DESDE O INÍCIO, com status=RUNNING, e não apenas
    # ao final. Uma execução que nunca termina (crash antes de qualquer
    # checkpoint, processo morto externamente) ainda deixa um manifest
    # RUNNING em disco — evidência de que a execução começou com esta
    # configuração, mesmo sem resultado.
    resolved = pipe._resolve_resume_and_rid()
    run_id = resolved[2]

    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    man = _manifest.build_crawl_manifest(
        run_id=run_id,
        entrypoint="crawl_massive.py",
        cli_args=vars(a),
        seeds_path=a.seeds,
        url_provider=a.llm_provider,
        url_model=a.llm_model,
        url_rep_file=a.rep_file,
        page_provider=(a.llm_provider if a.page_rep_file else None),
        page_model=(a.llm_model if a.page_rep_file else None),
        page_rep_file=a.page_rep_file,
        expansion_policy=a.expansion_policy,
        pdf_enabled=a.enable_pdf_text,
        language_filter=a.language,
        max_urls=a.max_urls,
        max_api_cost_usd=a.max_api_cost_usd,
        expand_depth=a.expand_depth,
        max_links_per_page=a.max_links_per_page,
        max_runtime_min=a.max_runtime_min,
        http_timeout_s=10.0,
        llm_timeout_s=600,
        http_retries=0,
        llm_retries_note=(
            "DeepSeek: 1 nova tentativa com response_format=json_object somente "
            "se a 1a resposta não produzir JSON parseável (LLMScorer.deepseek_retry_json_mode). "
            "Não é retry de falha de rede/timeout — nenhum provider tem retry de rede."
        ),
        per_domain_delay_s=a.per_domain_delay,
        global_delay_s=a.global_delay,
        robots_enabled=bool(robots),
        robots_block_on_error=a.robots_block_on_error,
        output_dir=a.output_dir,
        started_at=started_at,
        finished_at=None,
        execution_summary=None,
    )
    man["status"] = "RUNNING"
    manifest_path = _manifest.write_manifest(a.output_dir, run_id, man)
    print(f"[MASSIVE] Manifest (RUNNING): {manifest_path}")

    t0 = time.time()
    try:
        result = pipe.run(seeds, _resolved=resolved)
    except BaseException as exc:
        # Exceção não tratada (E2E-0 confirmou: sem try/except no loop
        # principal de runner.py) — registra FAILED e re-propaga; não
        # engolimos o erro, apenas garantimos que ele fica documentado no
        # manifest antes de subir.
        man["status"] = "FAILED"
        man["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        man["error"] = _manifest.sanitize_exception(exc)
        _manifest.write_manifest(a.output_dir, run_id, man)
        print(f"[MASSIVE] Manifest (FAILED): {manifest_path}")
        raise

    ex = result.get("execution", {})
    finished_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    print(f"\n[MASSIVE] Fim ({ex.get('stop_reason')}) em {(time.time()-t0)/60:.1f} min | "
          f"processadas={ex.get('urls_pre_classified')} | fila_restante={ex.get('queue_remaining')} | "
          f"retidas(corpus)={ex.get('pages_stored')}")
    if ex.get("stop_reason") != "queue_empty" and a.checkpoint:
        print(f"[MASSIVE] Retome com: --resume (checkpoint em {a.checkpoint})")

    # Repositório de Páginas: formado a partir do corpus primário já
    # persistido (structured_<rid>.jsonl), sem chamada LLM adicional.
    # Roda para COMPLETED e INTERRUPTED (ambos retornam result normalmente);
    # em FAILED (exceção acima), não roda — o structured_<rid>.jsonl parcial
    # permanece em disco e pode ser importado manualmente depois.
    _import_repository(a.output_dir, result.get("structured_jsonl"))

    # queue_empty (fronteira esgotada), max_urls (orçamento de URLs
    # atingido) e max_api_cost (orçamento financeiro atingido, E2E-6) são
    # TODOS conclusão planejada -> COMPLETED (E2E-2C, item 2 + E2E-6, item
    # 16 — atingir qualquer orçamento previamente definido representa
    # término planejado da execução, não uma interrupção). shutdown/
    # max_runtime continuam INTERRUPTED (trabalho pendente, resumível,
    # motivo externo/de segurança, não um objetivo atingido).
    man["status"] = ("COMPLETED"
                     if ex.get("stop_reason") in ("queue_empty", "max_urls", "max_api_cost")
                     else "INTERRUPTED")
    man["finished_at"] = finished_at
    man["execution_summary"] = ex
    manifest_path = _manifest.write_manifest(a.output_dir, run_id, man)
    print(f"[MASSIVE] Manifest ({man['status']}): {manifest_path}")


if __name__ == "__main__":
    main()
