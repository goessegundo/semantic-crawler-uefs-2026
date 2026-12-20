"""
Reexecução controlada da etapa de classificação pré-download (URL) sobre o
pool humano de 408 URLs (out_eval/pool_gold04/pool_enriched.csv), para as 13
abordagens originais do experimento_04.

Objetivo: eliminar a diferença de exposição entre pipelines (cada um seguiu
sua própria trajetória de crawl no experimento_04) executando as 13
abordagens sobre EXATAMENTE o mesmo conjunto de 408 URLs, com o MESMO
contexto de descoberta (âncora/título do link/texto ao redor/título da
página de origem) para todas.

Este script:
  - NÃO baixa páginas;
  - NÃO executa classificação de conteúdo/pós-download;
  - NÃO expande para novos candidatos;
  - NÃO calcula métricas contra o gold humano;
  - reaproveita as classes de scoring originais (GraphOntologyScorer,
    EmbeddingScorer, LLMScorer) e a lógica de decisão de
    CrawlerPipeline._score_url (runner.py), sem reimplementá-la.

Saída: <PROJECT_ROOT>\\experimento_04_pool_url\\ (diretório novo, isolado;
experimento_04 permanece intocado).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent))

from focused_crawler.discovery import (
    LinkContext, LinkRecord, ProvenanceStore, canonicalize,
)
from focused_crawler.scoring.ontology_graph import GraphOntologyScorer
from focused_crawler.scoring.embedding import EmbeddingScorer
from focused_crawler.scoring.llm import LLMScorer
from focused_crawler.telemetry import TelemetryCollector
from focused_crawler.provenance import hash_input, new_run_id

ROOT = Path(__file__).parent
EXPERIMENTO_04 = ROOT / "experimento_04"
POOL_CSV = ROOT / "out_eval" / "pool_gold04" / "pool_enriched.csv"
SEEDS_TXT = ROOT / "seeds.txt"
OWL_PATH = ROOT / "dominio.owl"
OUT_DIR = ROOT / "experimento_04_pool_url"

DOMAIN = "Transtorno do Espectro Autista (TEA)"
ONTO_THRESHOLD = 0.24
EMB_THRESHOLD = 0.18
EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

REP_FILES = {
    "google_scholar": ROOT / "representativo_google_scholar.txt",
    "google_geral": ROOT / "representativo_google_geral.txt",
    "ontologia": ROOT / "representativo_ontologia.txt",
}

LLM_PROVIDERS = {
    "gemini": dict(provider="gemini", model_name="models/gemini-3.1-flash-lite", base_url=None),
    "deepseek": dict(provider="deepseek_api", model_name="deepseek-v4-flash", base_url=None),
    "ollama": dict(provider="ollama", model_name="gemma2:2b", base_url="http://localhost:11434"),
}

# Ordem dos 13 approach_id, igual ao experimento_04/manifest.json
APPROACH_ORDER = (
    ["onto"]
    + [f"llm_gemini_representativo_{r}" for r in ("google_scholar", "google_geral", "ontologia")]
    + [f"llm_deepseek_representativo_{r}" for r in ("google_scholar", "google_geral", "ontologia")]
    + [f"llm_ollama_gemma2_representativo_{r}" for r in ("google_scholar", "google_geral", "ontologia")]
    + [f"emb_representativo_{r}" for r in ("google_scholar", "google_geral", "ontologia")]
)

CSV_FIELDS = [
    "url", "approach_id", "mode", "provider", "model", "representative_text",
    "decision", "score", "status", "reason", "t_ms",
    "anchor_text_used", "context_excerpt_used",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Pool de 408 URLs
# ---------------------------------------------------------------------------

def load_pool() -> List[str]:
    with POOL_CSV.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    urls = [r["url"].strip() for r in rows]

    assert len(urls) == 408, f"Esperado 408 URLs, obtido {len(urls)}"
    assert all(urls), "Existem URLs vazias no pool"
    assert len(set(urls)) == 408, f"Existem duplicatas: {len(urls) - len(set(urls))}"

    log(f"Pool carregado: {len(urls)} URLs (validado: 408, sem vazios, sem duplicatas)")
    return urls


# ---------------------------------------------------------------------------
# 2. Contexto canônico por URL (união das 13 trajetórias originais)
# ---------------------------------------------------------------------------

def build_canonical_store() -> ProvenanceStore:
    store = ProvenanceStore()

    seeds = [s.strip() for s in SEEDS_TXT.read_text(encoding="utf-8").splitlines() if s.strip()]
    for s in seeds:
        store.add_seed(canonicalize(s))
    log(f"Seeds registradas: {len(seeds)}")

    approach_dirs = sorted(
        d for d in EXPERIMENTO_04.iterdir()
        if d.is_dir() and d.name != "rep_sensitivity"
    )
    total_events = 0
    for adir in approach_dirs:
        disc_files = sorted(adir.glob("discoveries_*.jsonl"))
        for df in disc_files:
            with df.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    lr = LinkRecord(
                        target_url=rec["target_url"],
                        source_url=rec.get("source_url", ""),
                        source_title=rec.get("source_title", ""),
                        source_depth=rec.get("source_depth", 0),
                        target_depth=rec.get("target_depth", 0),
                        anchor_text=rec.get("anchor_text", ""),
                        link_title=rec.get("link_title", ""),
                        surrounding_text=rec.get("surrounding_text", ""),
                    )
                    store.add_link(lr, rec.get("seed_origins", []))
                    total_events += 1
    log(f"Eventos de descoberta agregados de {len(approach_dirs)} abordagens: {total_events}")
    return store


# ---------------------------------------------------------------------------
# 3. Scorers (uma instância por abordagem, reaproveitando as classes originais)
# ---------------------------------------------------------------------------

def build_scorers(only: Optional[set] = None):
    scorers = {}
    wanted = (lambda aid: only is None or aid in only)

    if wanted("onto"):
        log("Carregando GraphOntologyScorer (ontologia)...")
        scorers["onto"] = ("ontology", None, None, "", GraphOntologyScorer(
            owl_path=str(OWL_PATH), pt_only=False, domain_keywords=DOMAIN.split(),
        ))

    for rep_key, rep_path in REP_FILES.items():
        aid = f"emb_representativo_{rep_key}"
        if not wanted(aid):
            continue
        rep_text = rep_path.read_text(encoding="utf-8")
        log(f"Carregando EmbeddingScorer ({rep_key})...")
        scorers[aid] = ("embedding", None, EMB_MODEL, rep_key, EmbeddingScorer(
            domain=DOMAIN, representative_text=rep_text,
            model_name=EMB_MODEL, threshold=EMB_THRESHOLD,
        ))

    for prov_key, prov_cfg in LLM_PROVIDERS.items():
        prov_slug = "ollama_gemma2" if prov_key == "ollama" else prov_key
        for rep_key, rep_path in REP_FILES.items():
            aid = f"llm_{prov_slug}_representativo_{rep_key}"
            if not wanted(aid):
                continue
            rep_text = rep_path.read_text(encoding="utf-8")
            log(f"Inicializando LLMScorer ({prov_key} / {rep_key})...")
            scorer = LLMScorer(
                domain=DOMAIN, representative_text=rep_text,
                model_name=prov_cfg["model_name"], provider=prov_cfg["provider"],
                base_url=prov_cfg["base_url"], telemetry=TelemetryCollector(),
            )
            if not scorer.enabled:
                raise RuntimeError(f"Scorer LLM não habilitado: {aid} (credencial/serviço ausente)")
            scorers[aid] = ("llm", prov_cfg["provider"], prov_cfg["model_name"], rep_key, scorer)

    expected = set(APPROACH_ORDER) if only is None else only
    assert set(scorers) == expected, (
        f"Divergência de approach_id: {set(scorers) ^ expected}"
    )
    return scorers


# ---------------------------------------------------------------------------
# 4. Classificação pré-download — mesma lógica de CrawlerPipeline._score_url
#    (runner.py:630-667), extraída aqui sem alterar o comportamento original.
# ---------------------------------------------------------------------------

def score_one(mode: str, scorer, threshold: float, url: str, ctx: LinkContext):
    """Retorna (score, decision, status, reason). decision=None => PENDENTE."""
    try:
        if mode == "ontology":
            score = scorer.score(
                url, anchor_text=ctx.anchor_text(), context_text=ctx.embedding_context(),
            )
            decision = "ACCEPT" if score >= threshold else "REJECT"
            return score, decision, "COMPLETED", ""

        if mode == "embedding":
            decision, details = scorer.score(
                url, anchor_text=ctx.anchor_text(), context_text=ctx.embedding_context(),
            )
            score = details.get("score_embedding", 0.0) if details else 0.0
            if decision not in ("ACCEPT", "REJECT"):
                return score, None, "FAILED", "scorer_failed"
            return score, decision, "COMPLETED", ""

        if mode == "llm":
            decision, meta = scorer.score(
                url,
                anchor_text=ctx.anchor_text(),
                link_title=ctx.link_title_text(),
                surrounding_text=ctx.surrounding_text(),
                source_title=ctx.source_title_text(),
            )
            if decision not in ("ACCEPT", "REJECT"):
                reason = (meta or {}).get("reason", "scorer_failed")
                return 0.0, None, "FAILED", reason
            return 0.0, decision, "COMPLETED", ""

    except Exception as e:
        log(f"  [WARN] Falha na pré-classificação de {url}: {e}")
        return 0.0, None, "FAILED", "exception"

    return 0.0, None, "FAILED", "scorer_unrecognized"


def label_of(decision: Optional[str]) -> str:
    return decision if decision in ("ACCEPT", "REJECT") else "PENDENTE"


# ---------------------------------------------------------------------------
# 5. Execução principal
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                     help="Modo de teste: usa apenas as N primeiras URLs do pool "
                          "(NAO usar para a execucao oficial dos 408).")
    ap.add_argument("--out-dir", type=str, default=None,
                     help="Override do diretorio de saida (default: experimento_04_pool_url).")
    ap.add_argument("--only", type=str, default=None,
                     help="CSV de approach_id para restringir a execucao (teste).")
    args = ap.parse_args()

    global OUT_DIR
    if args.out_dir:
        OUT_DIR = Path(args.out_dir)

    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    log("=== Reexecução controlada — pré-download, pool de 408 URLs ===")
    if args.limit:
        log(f"[MODO TESTE] limit={args.limit} — NAO usar como resultado oficial")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    urls = load_pool()
    if args.limit:
        urls = urls[: args.limit]
    canon_urls = [canonicalize(u) for u in urls]

    store = build_canonical_store()
    contexts = {u: store.context_for(cu, depth=0) for u, cu in zip(urls, canon_urls)}

    only = set(args.only.split(",")) if args.only else None
    scorers = build_scorers(only=only)

    threshold_by_approach = {"onto": ONTO_THRESHOLD}
    for aid, (mode, *_r) in scorers.items():
        if mode == "embedding":
            threshold_by_approach[aid] = EMB_THRESHOLD

    consolidated_path = OUT_DIR / "consolidated_pool_url.csv"
    consolidated_f = consolidated_path.open("w", newline="", encoding="utf-8")
    consolidated_w = csv.DictWriter(consolidated_f, fieldnames=CSV_FIELDS)
    consolidated_w.writeheader()

    summary = {}

    run_order = [aid for aid in APPROACH_ORDER if aid in scorers]
    for aid in run_order:
        mode, provider, model, rep_key, scorer = scorers[aid]
        threshold = threshold_by_approach.get(aid)
        approach_dir = OUT_DIR / aid
        approach_dir.mkdir(parents=True, exist_ok=True)

        csv_path = approach_dir / "decisions_pool_url.csv"
        jsonl_path = approach_dir / "decisions_pool_url.jsonl"

        log(f"--- Abordagem {aid} ({mode}, {len(urls)} URLs) ---")
        t_approach0 = time.time()

        counts = {"ACCEPT": 0, "REJECT": 0, "PENDENTE": 0}
        rows = []

        with csv_path.open("w", newline="", encoding="utf-8") as cf, \
             jsonl_path.open("w", encoding="utf-8") as jf:
            writer = csv.DictWriter(cf, fieldnames=CSV_FIELDS)
            writer.writeheader()

            for i, url in enumerate(urls, 1):
                ctx = contexts[url]
                t0 = time.time()
                score, decision, status, reason = score_one(mode, scorer, threshold, url, ctx)
                t_ms = int((time.time() - t0) * 1000)

                label = label_of(decision)
                counts[label] += 1

                row = {
                    "url": url,
                    "approach_id": aid,
                    "mode": mode,
                    "provider": provider or "",
                    "model": model or "",
                    "representative_text": rep_key or "",
                    "decision": label,
                    "score": f"{score:.6f}" if score is not None else "",
                    "status": status,
                    "reason": reason,
                    "t_ms": t_ms,
                    "anchor_text_used": ctx.anchor_text(),
                    "context_excerpt_used": ctx.embedding_context()[:200],
                }
                writer.writerow(row)
                jf.write(json.dumps(row, ensure_ascii=False) + "\n")
                consolidated_w.writerow(row)
                rows.append(row)

                if i % 50 == 0 or i == len(urls):
                    log(f"  {i}/{len(urls)} — ACCEPT={counts['ACCEPT']} "
                        f"REJECT={counts['REJECT']} PENDENTE={counts['PENDENTE']}")

        elapsed = time.time() - t_approach0
        summary[aid] = {
            "mode": mode, "provider": provider, "model": model,
            "representative_text": rep_key,
            "n": len(rows), **counts,
            "total_time_s": round(elapsed, 1),
            "avg_time_ms": round(elapsed * 1000 / len(rows), 1) if rows else 0,
        }
        log(f"  Concluído {aid}: {counts} — {elapsed:.1f}s total, "
            f"{summary[aid]['avg_time_ms']:.0f}ms/URL em média")

        # config.json por abordagem (proveniência)
        rep_input = REP_FILES.get(rep_key) if rep_key else None
        inputs = []
        if aid == "onto":
            inputs = [hash_input(str(OWL_PATH))]
        elif rep_input is not None:
            inputs = [hash_input(str(rep_input))]
        config = {
            "run_id": new_run_id(),
            "approach_id": aid,
            "mode": mode,
            "provider": provider,
            "model": model,
            "representative_source": str(rep_input) if rep_input else None,
            "domain": DOMAIN,
            "threshold": threshold,
            "inputs": inputs,
            "n_urls": len(rows),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        (approach_dir / "config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    consolidated_f.close()

    # -----------------------------------------------------------------
    # Manifest de reprodutibilidade
    # -----------------------------------------------------------------
    pool_hash = hashlib.sha256("\n".join(sorted(canon_urls)).encode("utf-8")).hexdigest()
    rep_hashes = {k: hash_input(str(p)) for k, p in REP_FILES.items()}

    manifest = {
        "type": "pre_download_only_controlled_reexecution",
        "source_experiment": str(EXPERIMENTO_04),
        "pool_source": str(POOL_CSV),
        "pool_url_count": len(urls),
        "pool_url_sha256": pool_hash,
        "domain": DOMAIN,
        "thresholds": {
            "ontology": ONTO_THRESHOLD, "embedding": EMB_THRESHOLD,
            "llm": "binary_decision_no_threshold",
        },
        "embedding_model": EMB_MODEL,
        "llm_providers": LLM_PROVIDERS,
        "representative_texts": rep_hashes,
        "context_construction": (
            "uniao das evidencias de descoberta (discoveries_*.jsonl) das 13 "
            "execucoes originais de experimento_04, agregadas via "
            "focused_crawler.discovery.ProvenanceStore (mesma logica de "
            "agregacao/cap usada no crawler original) — contexto identico "
            "para todas as 13 abordagens re-executadas"
        ),
        "approaches": APPROACH_ORDER,
        "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "summary": summary,
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    log("=== Execução concluída. Manifest e resumo gravados em "
        f"{OUT_DIR / 'manifest.json'} ===")


if __name__ == "__main__":
    main()
