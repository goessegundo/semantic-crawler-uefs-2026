#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
FASE 2 (etapa definitiva corrigida) — aplica as 13 abordagens sobre o MESMO
snapshot de conteúdo persistido em disco por build_pool_snapshot.py.

Lê exclusivamente snapshot_index.jsonl + pages/*.txt (fase 1). NÃO faz novo
download, NÃO reextrai texto da internet, NÃO chama nenhum classificador de
URL/pré-download, NÃO usa pre_decision. Reaproveita (via import, sem alterar)
as funções de construção de scorer de classify_pool_content.py
(build_ontology_scorer, build_embedding_scorer, build_llm_scorer,
_provider_slug, CSV_FIELDS) — garante a MESMA lógica de instanciação de
scorer (mesmos limiares/modelos) já usada na execução complementar anterior.

A decisão de conteúdo em si reaproveita diretamente
PageClassifier._score_page(text, url) — o mesmo método "privado" já usado
por PageClassifier.classify() no restante do projeto — em vez de reimplementar
o dispatch por tipo de scorer. Isso garante, por construção, que a lógica de
decisão (ontologia: score_text >= onto_page_threshold; embedding:
score_embedding >= emb_page_threshold; LLM: decisão binária do provider) seja
IDÊNTICA à do resto do pipeline, sem risco de divergência entre este script e
page_classifier.py ao longo do tempo.

Uma única invocação cobre as 13 abordagens (ontologia + embedding/Gemini/
DeepSeek/Ollama × 3 representativos via --rep-files, plural) e escreve UM
ÚNICO manifest.json — evita o problema de manifest sobrescrito que exigiria
depois um script de merge (usado na execução complementar anterior).

Regra de PENDENTE: se snapshot_index marcar processable=false para uma URL
(download falhou OU assess_content rejeitou por conteúdo vazio/insuficiente/
bloqueado/PDF desabilitado), a linha de TODAS as 13 abordagens fica PENDENTE
(post_status=NOT_RUN ou FAILED, post_decision vazio) SEM chamar nenhum
scorer — nunca REJECT, e nunca inventando uma decisão sobre texto que não
existe.

Cada linha registra text_sha256 (do snapshot_index) — permite provar,
depois, que as 13 abordagens usaram o mesmo texto para uma dada URL.

Uso:
  python classify_pool_snapshot.py \
    --snapshot-dir experimento_04_pool_content_snapshot \
    --domain "Transtorno do Espectro Autista (TEA)" \
    --owl dominio.owl --include-ontology --onto-page-threshold 0.24 \
    --rep-files representativo_google_scholar.txt representativo_google_geral.txt representativo_ontologia.txt \
    --include-embedding --emb-model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 \
    --emb-threshold 0.18 --emb-page-threshold 0.54 \
    --llm-providers gemini deepseek_api ollama \
    --llm-model models/gemini-3.1-flash-lite --deepseek-model deepseek-v4-flash --ollama-models gemma2:2b \
    --experiment-dir experimento_04_pool_content_snapshot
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

from focused_crawler import provenance
from focused_crawler.telemetry import TelemetryCollector
from focused_crawler.scoring import PageClassifier

# Reaproveita (sem alterar) a lógica de construção de scorer já usada e
# validada em classify_pool_content.py — mesmas assinaturas, mesmo
# comportamento, garantindo scorers idênticos aos da execução complementar.
from classify_pool_content import (
    build_ontology_scorer, build_embedding_scorer, build_llm_scorer,
    _provider_slug, CSV_FIELDS as _BASE_CSV_FIELDS,
)

CSV_FIELDS = _BASE_CSV_FIELDS + ["text_sha256"]


def _now_ms() -> int:
    return int(time.time() * 1000)


# ── Leitura do snapshot ──────────────────────────────────────────────────────

def load_snapshot_index(snapshot_dir: Path) -> List[dict]:
    entries = []
    with (snapshot_dir / "snapshot_index.jsonl").open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def _duplicate_final_urls(entries: List[dict]) -> Dict[str, bool]:
    """Mesma política de build_pool.py/classify_pool_content.py: apenas
    registra URLs originais distintas que convergem para a mesma final_url —
    nunca mescla silenciosamente."""
    from collections import defaultdict
    by_final: Dict[str, List[str]] = defaultdict(list)
    for e in entries:
        fu = e.get("final_url") or ""
        if fu:
            by_final[fu].append(e["url"])
    dup_urls: Dict[str, bool] = {}
    for fu, us in by_final.items():
        if len(us) > 1:
            for u in us:
                dup_urls[u] = True
    return dup_urls


# ── Classificação de uma abordagem sobre o snapshot inteiro ──────────────────

def classify_approach_over_snapshot(
    approach_id: str,
    approach_kind: str,
    scorer,
    threshold: float,
    entries: List[dict],
    snapshot_dir: Path,
    exp_dir: Path,
    domain: str,
    experiment_run_id: str,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    representative_source: Optional[str] = None,
    params: Optional[dict] = None,
    telemetry: Optional[TelemetryCollector] = None,
    duplicate_urls: Optional[Dict[str, bool]] = None,
) -> dict:
    out_dir = exp_dir / approach_id
    out_dir.mkdir(parents=True, exist_ok=True)

    prov = provenance.record_run_provenance(
        out_dir,
        experiment_run_id=experiment_run_id,
        approach_id=approach_id,
        approach=approach_kind,
        domain=domain,
        params={**(params or {}), "source": "snapshot_unico"},
        input_paths=[],
        provider=provider,
        model=model,
        representative_source=representative_source,
        copy_inputs=False,
    )

    # PageClassifier._score_page opera sobre texto já extraído — não chama
    # extract_clean_text/extract_pdf_text de novo (essas rodaram uma única
    # vez na fase 1). enable_pdf_text aqui não tem efeito (só é consultado
    # por .classify(), que não usamos).
    pc = PageClassifier(scorer=scorer, threshold=threshold, enable_pdf_text=False)
    rid = prov["run_id"]
    csv_path = out_dir / f"pool_decisions_{rid}.csv"

    def _cost_now() -> float:
        return telemetry.snapshot()["cost"] if telemetry else 0.0

    rows = []
    for e in entries:
        url = e["url"]
        row = {f: "" for f in CSV_FIELDS}
        row["url"] = url
        row["original_url"] = e.get("original_url", url)
        row["final_url"] = e.get("final_url", "")
        row["redirected"] = bool(e.get("redirected"))
        row["duplicate_final_url"] = bool(duplicate_urls and duplicate_urls.get(url))
        row["content_type"] = e.get("content_type", "")
        row["is_pdf"] = bool(e.get("is_pdf"))
        row["download_status"] = e.get("download_status", "")
        row["download_reason"] = e.get("download_reason", "")
        row["clean_text_chars"] = e.get("clean_text_chars", 0)
        row["sent_text_chars"] = 0
        row["language"] = e.get("language", "")
        row["text_sha256"] = e.get("text_sha256") or ""

        if not e.get("processable"):
            # PENDENTE para TODAS as abordagens, sem chamar scorer — mesma
            # regra para as 13, decidida uma única vez na fase 1.
            row["post_status"] = "NOT_RUN" if e.get("download_status") != "COMPLETED" else "FAILED"
            row["post_reason"] = e.get("reason") or ""
            row["stored"] = False
            rows.append(row)
            continue

        text_path = e.get("text_path")
        text = Path(text_path).read_text(encoding="utf-8", errors="replace") if text_path else ""

        cost_a = _cost_now()
        t0 = _now_ms()
        try:
            decision, score, status, scorer_reason = pc._score_page(text, url)
        except Exception as exc:
            print(f"[WARN] Falha na classificação de conteúdo de {url} ({approach_id}): {exc}")
            decision, score, status, scorer_reason = None, 0.0, "FAILED", "classify_exception"
        t_ms = _now_ms() - t0
        post_cost = round(_cost_now() - cost_a, 8)

        stored = status == "COMPLETED" and decision == "ACCEPT"

        row["post_status"] = status
        row["post_decision"] = decision or ""
        row["post_score"] = f"{score:.4f}"
        row["post_reason"] = scorer_reason if status == "FAILED" else ""
        row["sent_text_chars"] = len(text) if status == "COMPLETED" else 0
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
    print(f"[SNAPSHOT-CLS] {approach_id:55s} total={len(rows):4d} "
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


# ── CLI ──────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="Fase 2 (etapa definitiva): classifica as 13 abordagens sobre o snapshot único."
    )
    p.add_argument("--snapshot-dir", required=True, help="Diretório do snapshot (build_pool_snapshot.py).")
    p.add_argument("--domain", required=True)
    p.add_argument("--experiment-dir", required=True)

    p.add_argument("--owl")
    p.add_argument("--pt-only", action="store_true")
    p.add_argument("--include-ontology", action="store_true")
    p.add_argument("--onto-page-threshold", type=float, default=0.24)

    p.add_argument("--rep-files", nargs="+", default=[],
                    help="Um ou mais textos representativos (.txt) — uma passagem completa de "
                         "embedding/Gemini/DeepSeek/Ollama por arquivo.")

    p.add_argument("--include-embedding", action="store_true")
    p.add_argument("--emb-model",
                    default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    p.add_argument("--emb-threshold", type=float, default=0.30,
                    help="Usado só na instanciação do EmbeddingScorer (proveniência); NÃO afeta a "
                         "decisão de conteúdo, que usa exclusivamente --emb-page-threshold.")
    p.add_argument("--emb-page-threshold", type=float, default=0.56)

    p.add_argument("--llm-providers", nargs="+", choices=["gemini", "ollama", "deepseek_api"], default=[])
    p.add_argument("--llm-model", default="models/gemini-3.1-flash-lite")
    p.add_argument("--llm-base-url", default=None)
    p.add_argument("--deepseek-model", default="deepseek-v4-flash")
    p.add_argument("--deepseek-base-url", default=None)
    p.add_argument("--ollama-models", nargs="+", default=None, metavar="MODEL")
    p.add_argument("--ollama-base-url", default=None)

    a = p.parse_args()

    exp_dir = Path(a.experiment_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir = Path(a.snapshot_dir)
    experiment_run_id = provenance.new_run_id()

    entries = load_snapshot_index(snapshot_dir)
    print(f"[SNAPSHOT-CLS] {len(entries)} URLs lidas de {snapshot_dir / 'snapshot_index.jsonl'}")
    n_processable = sum(1 for e in entries if e.get("processable"))
    print(f"[SNAPSHOT-CLS] processable={n_processable}  pendente={len(entries) - n_processable}")

    duplicate_urls = _duplicate_final_urls(entries)

    manifest = {
        "experiment_dir": str(exp_dir.resolve()),
        "snapshot_dir": str(snapshot_dir.resolve()),
        "experiment_run_id": experiment_run_id,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_pool_urls": len(entries),
        "approaches": {},
    }

    if a.include_ontology:
        if not a.owl:
            raise SystemExit("[ERRO] --include-ontology requer --owl.")
        print("\n[ONTO] Carregando GraphOntologyScorer...")
        scorer = build_ontology_scorer(a)
        info = classify_approach_over_snapshot(
            "onto", "ontology", scorer, a.onto_page_threshold, entries, snapshot_dir,
            exp_dir, a.domain, experiment_run_id,
            params={"onto_page_threshold": a.onto_page_threshold, "pt_only": a.pt_only},
            duplicate_urls=duplicate_urls,
        )
        manifest["approaches"]["onto"] = info

    for rep_file in a.rep_files:
        rep_text = Path(rep_file).read_text(encoding="utf-8")
        rep_stem = Path(rep_file).stem

        for provider in a.llm_providers:
            if provider == "ollama":
                models = a.ollama_models or ["gemma2:2b"]
                for model in models:
                    telemetry = TelemetryCollector()
                    print(f"\n[LLM] Inicializando LLMScorer (ollama/{model}, {rep_stem})...")
                    scorer = build_llm_scorer(a, rep_text, "ollama", model, a.ollama_base_url, telemetry)
                    slug = _provider_slug("ollama", model)
                    key = f"llm_{slug}_{rep_stem}"
                    info = classify_approach_over_snapshot(
                        key, "llm", scorer, 0.0, entries, snapshot_dir, exp_dir, a.domain,
                        experiment_run_id, provider="ollama", model=model,
                        representative_source=Path(rep_file).name,
                        params={"rep_file": rep_file}, telemetry=telemetry,
                        duplicate_urls=duplicate_urls,
                    )
                    manifest["approaches"][key] = info
            elif provider == "deepseek_api":
                telemetry = TelemetryCollector()
                print(f"\n[LLM] Inicializando LLMScorer (deepseek_api, {rep_stem})...")
                scorer = build_llm_scorer(a, rep_text, "deepseek_api", a.deepseek_model,
                                          a.deepseek_base_url, telemetry)
                key = f"llm_deepseek_{rep_stem}"
                info = classify_approach_over_snapshot(
                    key, "llm", scorer, 0.0, entries, snapshot_dir, exp_dir, a.domain,
                    experiment_run_id, provider="deepseek_api", model=a.deepseek_model,
                    representative_source=Path(rep_file).name,
                    params={"rep_file": rep_file}, telemetry=telemetry,
                    duplicate_urls=duplicate_urls,
                )
                manifest["approaches"][key] = info
            else:  # gemini
                telemetry = TelemetryCollector()
                print(f"\n[LLM] Inicializando LLMScorer (gemini, {rep_stem})...")
                scorer = build_llm_scorer(a, rep_text, "gemini", a.llm_model,
                                          a.llm_base_url, telemetry)
                key = f"llm_gemini_{rep_stem}"
                info = classify_approach_over_snapshot(
                    key, "llm", scorer, 0.0, entries, snapshot_dir, exp_dir, a.domain,
                    experiment_run_id, provider="gemini", model=a.llm_model,
                    representative_source=Path(rep_file).name,
                    params={"rep_file": rep_file}, telemetry=telemetry,
                    duplicate_urls=duplicate_urls,
                )
                manifest["approaches"][key] = info

        if a.include_embedding:
            print(f"\n[EMB] Inicializando EmbeddingScorer ({rep_stem})...")
            scorer = build_embedding_scorer(a, rep_text)
            key = f"emb_{rep_stem}"
            info = classify_approach_over_snapshot(
                key, "embedding", scorer, a.emb_page_threshold, entries, snapshot_dir,
                exp_dir, a.domain, experiment_run_id,
                model=a.emb_model, representative_source=Path(rep_file).name,
                params={"rep_file": rep_file, "emb_page_threshold": a.emb_page_threshold},
                duplicate_urls=duplicate_urls,
            )
            manifest["approaches"][key] = info

    manifest["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    manifest_path = exp_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SNAPSHOT-CLS] Manifesto único ({len(manifest['approaches'])} abordagens): {manifest_path}")
    print("[SNAPSHOT-CLS] Nenhuma métrica calculada. evaluate_runs.py NÃO foi chamado.")


if __name__ == "__main__":
    main()
