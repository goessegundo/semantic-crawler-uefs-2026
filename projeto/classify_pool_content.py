#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Classificação de conteúdo sobre o POOL FIXO — etapa 2 do experimento controlado
(orientação de 2026-07-10/11; ver NOTA_METODOLOGICA.md).

Fluxo do experimento:
  1. Cada abordagem roda sua própria classificação de URL (run_experiments.py).
  2. build_pool.py forma o pool (URLs ACCEPT por >= 1 abordagem na etapa de URL).
  3. A especialista anota o pool + seeds.
  4. ESTE SCRIPT: todas as abordagens classificam o CONTEÚDO das MESMAS páginas
     do pool — download único e compartilhado por URL, sem expansão de fronteira
     (esta fase não descobre URLs novas; é avaliação de conteúdo sobre um
     conjunto fixo, para comparação justa entre abordagens).
  5. O experimento controlado termina quando todas as abordagens tiverem
     classificado o pool.

NÃO confundir com o crawler definitivo (pós-experimento): depois de escolhidos
os melhores classificadores (de URL e de conteúdo), o crawler volta ao fluxo
iterativo normal (fila → classificação de URL → download → classificação de
conteúdo → só ACCEPT expande), implementado em runner.py/run_experiments.py.
Este script NÃO altera runner.py nem run_experiments.py.

Uso típico:

  python classify_pool_content.py \
    --pool-csv out_eval/pool/pool_urls.csv \
    --domain "Transtorno do Espectro Autista (TEA)" \
    --owl dominio.owl \
    --rep-file representativo_google_scholar.txt \
    --include-ontology --include-embedding \
    --llm-providers gemini deepseek_api ollama \
    --llm-model models/gemini-3.1-flash-lite \
    --deepseek-model deepseek-v4-flash \
    --ollama-models gemma2:2b \
    --onto-page-threshold 0.24 --emb-page-threshold 0.56 \
    --experiment-dir experimento_04_pool_content \
    --relevance-judgments out_eval/pool/gold_pool.csv

Configuração PRINCIPAL (5 abordagens): ontologia, embedding, Gemini, DeepSeek,
Ollama gemma2:2b. llama3.2:3b foi excluído da execução principal por
inviabilidade de custo temporal (timeouts recorrentes com representação
textual única) — ver NOTA_METODOLOGICA.md, adendo 2026-07-11. Continua
suportado como análise exploratória: passe --ollama-models llama3.2:3b
explicitamente (fora da configuração oficial) se quiser reexecutá-lo.

Saídas (mesmo formato de manifest.json do run_experiments.py — evaluate_runs.py
funciona sem alteração via --decisions LABEL=PATH):

  <experiment-dir>/manifest.json
  <experiment-dir>/<approach_id>/
      config.json           proveniência (run_id, params, hash dos insumos)
      pool_decisions_<rid>.csv   1 linha por URL do pool (ver CSV_FIELDS)
  <experiment-dir>/downloads_pool.jsonl   telemetria do download único e
                                          compartilhado (todas as abordagens
                                          reaproveitam o MESMO html/raw_bytes)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from focused_crawler import downloader, provenance
from focused_crawler import metrics as metrics_mod
from focused_crawler.telemetry import TelemetryCollector
from focused_crawler.discovery import canonicalize
from focused_crawler.scoring import (
    GraphOntologyScorer, LLMScorer, EmbeddingScorer, PageClassifier,
)

CSV_FIELDS = [
    "url", "original_url", "final_url", "redirected", "duplicate_final_url",
    "content_type", "is_pdf",
    "download_status", "download_reason",
    "post_status", "post_decision", "post_score", "post_reason",
    "clean_text_chars", "sent_text_chars", "language",
    "stored", "t_ms_page", "post_cost",
    "decision",   # compat: decision == post_decision (para evaluate_runs.py)
]


def _now_ms() -> int:
    return int(time.time() * 1000)


# ---------------------------------------------------------------------------
# 1) Leitura do pool
# ---------------------------------------------------------------------------

def load_pool_urls(pool_csv: str) -> List[str]:
    """Lê a coluna 'url' de pool_urls.csv (ou de qualquer CSV com essa coluna),
    deduplicando e preservando a ordem."""
    urls: List[str] = []
    seen = set()
    with open(pool_csv, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        if "url" not in (reader.fieldnames or []):
            raise SystemExit(f"[ERRO] Coluna 'url' não encontrada em {pool_csv}.")
        for row in reader:
            u = (row.get("url") or "").strip()
            if u and u not in seen:
                seen.add(u)
                urls.append(u)
    return urls


# ---------------------------------------------------------------------------
# 2) Download único e compartilhado por URL
# ---------------------------------------------------------------------------

def download_pool_once(
    urls: List[str], out_dir: Path, timeout_s: float = 20.0
) -> Dict[str, downloader.DownloadResult]:
    """
    Baixa cada URL do pool EXATAMENTE UMA VEZ. O mesmo DownloadResult (mesmo
    html/raw_bytes) é reaproveitado por TODAS as abordagens na etapa de
    classificação — garantia forte de mesma entrada-base, mais forte que
    reaproveitar arquivos salvos por execuções passadas (que podem ter sido
    baixados em momentos/condições diferentes por cada abordagem).
    """
    results: Dict[str, downloader.DownloadResult] = {}
    log_path = out_dir / "downloads_pool.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as logf:
        for i, url in enumerate(urls, 1):
            print(f"[POOL-DL] ({i}/{len(urls)}) {url}")
            dl = downloader.download(url, timeout_s=timeout_s)
            results[url] = dl
            logf.write(json.dumps(dl.to_record(), ensure_ascii=False) + "\n")

    return results


def _report_duplicate_final_urls(
    downloads: Dict[str, downloader.DownloadResult]
) -> Dict[str, List[str]]:
    """
    Detecta URLs ORIGINAIS distintas do pool que convergem para a MESMA
    final_url (redirecionamento) — apenas registra/avisa, NUNCA mescla
    silenciosamente (mesma política de build_pool.py).
    """
    from collections import defaultdict
    by_final: Dict[str, List[str]] = defaultdict(list)
    for url, dl in downloads.items():
        fu = canonicalize(dl.final_url) if dl.final_url else ""
        if fu:
            by_final[fu].append(url)
    dups = {fu: sorted(us) for fu, us in by_final.items() if len(us) > 1}
    if dups:
        print(f"\n[POOL] AVISO: {len(dups)} final_url distintas alcançadas por mais "
              f"de uma URL original do pool (redirecionamento convergente):")
        for fu, us in dups.items():
            print(f"[POOL]   final_url={fu}")
            for u in us:
                print(f"[POOL]     <- {u}")
    return dups


# ---------------------------------------------------------------------------
# 3) Construção de scorers (mesma lógica de runner.py::build_pipeline)
# ---------------------------------------------------------------------------

def build_ontology_scorer(a: argparse.Namespace) -> GraphOntologyScorer:
    return GraphOntologyScorer(
        owl_path=a.owl, pt_only=a.pt_only, domain_keywords=a.domain.split(),
    )


def build_embedding_scorer(a: argparse.Namespace, rep_text: str) -> EmbeddingScorer:
    return EmbeddingScorer(
        domain=a.domain, representative_text=rep_text,
        model_name=a.emb_model, threshold=a.emb_threshold,
    )


def build_llm_scorer(
    a: argparse.Namespace, rep_text: str,
    provider: str, model: str, base_url: Optional[str],
    telemetry: TelemetryCollector,
) -> LLMScorer:
    return LLMScorer(
        domain=a.domain, representative_text=rep_text,
        model_name=model, provider=provider, base_url=base_url,
        telemetry=telemetry,
    )


def _provider_slug(provider: str, model: str = "") -> str:
    base = provider.replace("_api", "")
    if base == "ollama" and model:
        model_slug = model.split(":")[0].replace("/", "_").replace(".", "")
        return f"ollama_{model_slug}"
    return base


# ---------------------------------------------------------------------------
# 4) Classificação de conteúdo de UMA abordagem sobre o pool inteiro
# ---------------------------------------------------------------------------

def classify_approach_over_pool(
    approach_id: str,
    approach_kind: str,           # "ontology" | "llm" | "embedding"
    scorer,
    threshold: float,
    urls: List[str],
    downloads: Dict[str, downloader.DownloadResult],
    exp_dir: Path,
    domain: str,
    experiment_run_id: str,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    representative_source: Optional[str] = None,
    params: Optional[dict] = None,
    telemetry: Optional[TelemetryCollector] = None,
    duplicate_urls: Optional[set] = None,
    enable_pdf_text: bool = False,
) -> dict:
    """
    Roda a classificação de CONTEÚDO (pós-download) de uma abordagem sobre
    TODAS as URLs do pool, reaproveitando o download já feito (nunca baixa de
    novo). Não expande fronteira — escreve 1 linha por URL do pool.
    """
    out_dir = exp_dir / approach_id
    out_dir.mkdir(parents=True, exist_ok=True)

    prov = provenance.record_run_provenance(
        out_dir,
        experiment_run_id=experiment_run_id,
        approach_id=approach_id,
        approach=approach_kind,
        domain=domain,
        params={**(params or {}), "enable_pdf_text": enable_pdf_text},
        input_paths=[],
        provider=provider,
        model=model,
        representative_source=representative_source,
        copy_inputs=False,
    )

    pc = PageClassifier(scorer=scorer, threshold=threshold, enable_pdf_text=enable_pdf_text)
    rid = prov["run_id"]
    csv_path = out_dir / f"pool_decisions_{rid}.csv"

    def _cost_now() -> float:
        return telemetry.snapshot()["cost"] if telemetry else 0.0

    rows = []
    for url in urls:
        dl = downloads[url]
        row = {f: "" for f in CSV_FIELDS}
        row["url"] = url
        row["original_url"] = url
        row["final_url"] = dl.final_url or ""
        row["redirected"] = bool(
            dl.final_url and canonicalize(dl.final_url) != canonicalize(url))
        row["duplicate_final_url"] = bool(duplicate_urls and url in duplicate_urls)
        row["content_type"] = dl.content_type or ""
        row["is_pdf"] = dl.is_pdf
        row["download_status"] = dl.download_status
        row["download_reason"] = (dl.error_type or "") if dl.download_status == "FAILED" else ""

        if dl.download_status != "COMPLETED":
            row["post_status"] = "NOT_RUN"
            row["stored"] = False
            rows.append(row)
            continue

        cost_a = _cost_now()
        t0 = _now_ms()
        try:
            decision, details = pc.classify(dl.html, url, is_pdf=dl.is_pdf, raw_bytes=dl.raw_bytes)
        except Exception as e:
            print(f"[WARN] Falha na classificação de conteúdo de {url} ({approach_id}): {e}")
            decision, details = None, {"status": "FAILED", "reason": "classify_exception"}
        t_ms = _now_ms() - t0
        post_cost = round(_cost_now() - cost_a, 8)

        status = details.get("status", "FAILED")
        stored = status == "COMPLETED" and decision == "ACCEPT"

        row["post_status"] = status
        row["post_decision"] = decision or ""
        row["post_score"] = f"{details.get('score', 0.0):.4f}"
        row["post_reason"] = details.get("reason", "") if status == "FAILED" else ""
        row["clean_text_chars"] = details.get("clean_text_chars", "")
        row["sent_text_chars"] = details.get("sent_text_chars", "")
        row["language"] = details.get("language", "")
        row["stored"] = stored
        row["t_ms_page"] = t_ms
        row["post_cost"] = f"{post_cost:.8f}"
        row["decision"] = decision or ""
        rows.append(row)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    if telemetry is not None:
        llm_calls_path = out_dir / f"llm_calls_{rid}.jsonl"
        telemetry.write_jsonl(llm_calls_path)

    n_accept = sum(1 for r in rows if r["post_decision"] == "ACCEPT")
    n_pending = sum(1 for r in rows if r["post_status"] in ("FAILED", "NOT_RUN"))
    print(f"[POOL] {approach_id:55s} total={len(rows):4d} "
          f"ACCEPT={n_accept:4d} PENDENTE={n_pending:4d}")

    return {
        "mode": approach_kind,
        "provider": provider,
        "model": model,
        "output_dir": str(out_dir),
        "decisions_csv": str(csv_path),
        "run_id": rid,
        "config_json": str(out_dir / "config.json"),
        "representative_source": representative_source,
    }


# ---------------------------------------------------------------------------
# 5) Avaliação vs. gold (reaproveita focused_crawler.metrics; pool não tem
#    etapa de pré-classificação de URL, então usamos só as métricas de
#    conteúdo — pre_metrics não se aplica aqui)
# ---------------------------------------------------------------------------

def evaluate_pool(manifest_approaches: dict, gold_path: str, out_dir: Path) -> dict:
    from evaluate_runs import load_relevance_judgments
    gold = load_relevance_judgments(gold_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for key, info in manifest_approaches.items():
        rows = metrics_mod.load_rows(info["decisions_csv"])
        report[key] = {
            "post_observed": metrics_mod.post_observed_metrics(rows, gold),
            "end_to_end": metrics_mod.end_to_end_metrics(rows, gold),
            "technical_failures": metrics_mod.technical_failure_breakdown(rows),
        }
    path = out_dir / "pool_content_metrics.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[EVAL] Métricas do pool salvas em: {path}")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="Classificação de conteúdo sobre o pool fixo (etapa 2 do experimento)."
    )
    p.add_argument("--pool-csv", required=True, help="pool_urls.csv (build_pool.py).")
    p.add_argument("--domain", required=True)
    p.add_argument("--experiment-dir", required=True)

    p.add_argument("--owl", help="Arquivo OWL (obrigatório se --approaches incluir ontology).")
    p.add_argument("--threshold", type=float, default=0.28,
                   help="(compat) não usado na classificação de conteúdo; onto usa --onto-page-threshold.")
    p.add_argument("--pt-only", action="store_true")
    p.add_argument("--onto-page-threshold", type=float, default=0.24)

    p.add_argument("--rep-file", help="Texto representativo (.txt) para LLM/Embedding.")

    p.add_argument("--llm-providers", nargs="+",
                   choices=["gemini", "ollama", "deepseek_api"], default=[])
    p.add_argument("--llm-model", default="models/gemini-3.1-flash-lite")
    p.add_argument("--llm-base-url", default=None)
    p.add_argument("--deepseek-model", default="deepseek-v4-flash")
    p.add_argument("--deepseek-base-url", default=None)
    p.add_argument("--ollama-models", nargs="+", default=None, metavar="MODEL",
                   help="Default (omitido): [gemma2:2b] — modelo local oficial da "
                        "execução principal. llama3.2:3b é suportado mas NÃO é default "
                        "(excluído da configuração oficial por inviabilidade de custo "
                        "temporal — ver NOTA_METODOLOGICA.md); passe explicitamente para "
                        "reexecutar como análise exploratória.")
    p.add_argument("--ollama-base-url", default=None)

    p.add_argument("--include-embedding", action="store_true",
                   help="Inclui a abordagem embedding (requer --rep-file).")
    p.add_argument("--emb-model",
                   default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    p.add_argument("--emb-threshold", type=float, default=0.30)
    p.add_argument("--emb-page-threshold", type=float, default=0.56)

    p.add_argument("--include-ontology", action="store_true")

    p.add_argument("--enable-pdf-text", action="store_true",
                   help="Habilita extração/classificação de PDF textual (pypdf), "
                        "repassado a todas as abordagens. Default: DESABILITADO — PDF "
                        "fica fora do escopo processável (PENDENTE, reason=pdf_disabled). "
                        "Uso exploratório apenas; ver NOTA_METODOLOGICA.md, adendo "
                        "2026-07-11.")
    p.add_argument("--relevance-judgments", default=None,
                   help="Gold da especialista sobre o pool (CSV url,final_label).")
    p.add_argument("--download-timeout", type=float, default=20.0)

    a = p.parse_args()

    exp_dir = Path(a.experiment_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    experiment_run_id = provenance.new_run_id()

    urls = load_pool_urls(a.pool_csv)
    print(f"[POOL] {len(urls)} URLs únicas lidas de {a.pool_csv}")

    print(f"\n[POOL] Baixando {len(urls)} URLs (uma vez, compartilhado entre abordagens)...")
    downloads = download_pool_once(urls, exp_dir, timeout_s=a.download_timeout)
    n_ok = sum(1 for d in downloads.values() if d.download_status == "COMPLETED")
    print(f"[POOL] Downloads concluídos: {n_ok}/{len(urls)}")

    dup_groups = _report_duplicate_final_urls(downloads)
    duplicate_urls = {u for us in dup_groups.values() for u in us}

    manifest = {
        "experiment_dir": str(exp_dir.resolve()),
        "pool_csv": str(Path(a.pool_csv).resolve()),
        "experiment_run_id": experiment_run_id,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_pool_urls": len(urls),
        "approaches": {},
    }

    rep_text = Path(a.rep_file).read_text(encoding="utf-8") if a.rep_file else ""
    rep_stem = Path(a.rep_file).stem if a.rep_file else ""

    if a.include_ontology:
        if not a.owl:
            raise SystemExit("[ERRO] --include-ontology requer --owl.")
        print("\n[ONTO] Carregando GraphOntologyScorer...")
        scorer = build_ontology_scorer(a)
        info = classify_approach_over_pool(
            "onto", "ontology", scorer, a.onto_page_threshold, urls, downloads,
            exp_dir, a.domain, experiment_run_id,
            params={"onto_page_threshold": a.onto_page_threshold, "pt_only": a.pt_only},
            duplicate_urls=duplicate_urls, enable_pdf_text=a.enable_pdf_text,
        )
        manifest["approaches"]["onto"] = info

    for provider in a.llm_providers:
        if provider == "ollama":
            models = a.ollama_models or ["gemma2:2b"]
            for model in models:
                telemetry = TelemetryCollector()   # 1 coletor por modelo — não misturar custo
                print(f"\n[LLM] Inicializando LLMScorer (ollama/{model})...")
                scorer = build_llm_scorer(a, rep_text, "ollama", model, a.ollama_base_url, telemetry)
                slug = _provider_slug("ollama", model)
                key = f"llm_{slug}_{rep_stem}"
                info = classify_approach_over_pool(
                    key, "llm", scorer, 0.0, urls, downloads, exp_dir, a.domain,
                    experiment_run_id, provider="ollama", model=model,
                    representative_source=Path(a.rep_file).name if a.rep_file else None,
                    params={"rep_file": a.rep_file}, telemetry=telemetry,
                    duplicate_urls=duplicate_urls, enable_pdf_text=a.enable_pdf_text,
                )
                manifest["approaches"][key] = info
        elif provider == "deepseek_api":
            telemetry = TelemetryCollector()
            print("\n[LLM] Inicializando LLMScorer (deepseek_api)...")
            scorer = build_llm_scorer(a, rep_text, "deepseek_api", a.deepseek_model,
                                      a.deepseek_base_url, telemetry)
            key = f"llm_deepseek_{rep_stem}"
            info = classify_approach_over_pool(
                key, "llm", scorer, 0.0, urls, downloads, exp_dir, a.domain,
                experiment_run_id, provider="deepseek_api", model=a.deepseek_model,
                representative_source=Path(a.rep_file).name if a.rep_file else None,
                params={"rep_file": a.rep_file}, telemetry=telemetry,
                duplicate_urls=duplicate_urls, enable_pdf_text=a.enable_pdf_text,
            )
            manifest["approaches"][key] = info
        else:  # gemini
            telemetry = TelemetryCollector()
            print("\n[LLM] Inicializando LLMScorer (gemini)...")
            scorer = build_llm_scorer(a, rep_text, "gemini", a.llm_model,
                                      a.llm_base_url, telemetry)
            key = f"llm_gemini_{rep_stem}"
            info = classify_approach_over_pool(
                key, "llm", scorer, 0.0, urls, downloads, exp_dir, a.domain,
                experiment_run_id, provider="gemini", model=a.llm_model,
                representative_source=Path(a.rep_file).name if a.rep_file else None,
                params={"rep_file": a.rep_file}, telemetry=telemetry,
                duplicate_urls=duplicate_urls, enable_pdf_text=a.enable_pdf_text,
            )
            manifest["approaches"][key] = info

    if a.include_embedding:
        if not a.rep_file:
            raise SystemExit("[ERRO] --include-embedding requer --rep-file.")
        print("\n[EMB] Inicializando EmbeddingScorer...")
        scorer = build_embedding_scorer(a, rep_text)
        key = f"emb_{rep_stem}"
        info = classify_approach_over_pool(
            key, "embedding", scorer, a.emb_page_threshold, urls, downloads,
            exp_dir, a.domain, experiment_run_id,
            model=a.emb_model, representative_source=Path(a.rep_file).name,
            params={"rep_file": a.rep_file, "emb_page_threshold": a.emb_page_threshold},
            duplicate_urls=duplicate_urls, enable_pdf_text=a.enable_pdf_text,
        )
        manifest["approaches"][key] = info

    manifest["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest_path = exp_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[POOL] Manifesto: {manifest_path}")

    if a.relevance_judgments:
        evaluate_pool(manifest["approaches"], a.relevance_judgments, exp_dir / "eval")
    else:
        print("\n[POOL] --relevance-judgments não fornecido; avaliação pulada "
              "(pode ser feita depois com evaluate_runs.py --decisions chave=caminho).")

    print(f"\n{'='*60}\n[POOL] CLASSIFICAÇÃO DO POOL CONCLUÍDA\n{'='*60}")


if __name__ == "__main__":
    main()
