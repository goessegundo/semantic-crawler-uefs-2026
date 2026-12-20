#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Forma o POOL ENRIQUECIDO para anotação humana e construção do gold standard.

Complementa build_pool.py (que gera pool_urls.csv / pool_template.csv com
decisão PRÉ de cada abordagem). Este script lê os mesmos artefatos do
experimento (sem modificá-los) e agrega, por URL, um conjunto mais completo
de campos técnicos e de conteúdo — necessário para (a) o pesquisador decidir
o que é anotável e o que é pendência técnica, e (b) dar contexto mínimo
(título/trecho) à especialista sem precisar reabrir cada HTML manualmente.

Fontes lidas por abordagem (nunca escritas/modificadas):
  decisions_*.jsonl    — registro completo por URL (pré e pós classificação)
  downloads_*.jsonl    — detalhes técnicos de download (http_status, redirect_chain, ...)
  structured_*.jsonl   — título/trecho quando a extração estruturada rodou

Segue a mesma decisão metodológica de build_pool.py: o pool TEMÁTICO contém
apenas URLs com pre_decision=ACCEPT por >= 1 abordagem (ver NOTA_METODOLOGICA.md
e REFATORACAO.md, adendo 2026-07-10, item 4). PENDENTE != REJECT (adendo item 1).

Saídas (em --output, default out_eval/pool_gold04):
  pool_enriched.csv          — pool completo, todos os campos
  pool_enriched.jsonl        — idem, um objeto JSON por linha
  pool_processavel.csv       — subconjunto com conteúdo observável por >=1 abordagem
  pool_pendente_tecnico.csv  — subconjunto sem conteúdo observável em nenhuma abordagem
                                (coluna motivo_tecnico indica a causa predominante)

Uso:
  python build_pool_enriched.py --experiment-dir experimento_04 --output out_eval/pool_gold04
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ── Leitura de JSONL ─────────────────────────────────────────────────────────

def _read_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _find_jsonl(directory: Path, prefix: str) -> Optional[Path]:
    files = sorted(directory.glob(f"{prefix}_*.jsonl"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


# ── Classificação de status técnico ─────────────────────────────────────────

# Motivos técnicos reconhecidos, na ordem de prioridade usada para escolher o
# motivo predominante quando várias abordagens falharam por razões diferentes
# na mesma URL. Alinhado ao vocabulário observado em download_reason/post_reason
# (ver REFATORACAO.md, adendo 2026-07-10, item 1: PENDENTE != REJECT).
_REASON_ORDER = [
    "pdf_disabled",
    "http_403", "http_404", "http_500", "http_429", "http_400", "http_outro",
    "download_timeout",
    "llm_timeout",
    "blocked_or_gated",
    "insufficient_content",
    "empty_text",
    "conexao_instavel",       # ConnectionError / SSLError no download
    "conteudo_indisponivel",  # catch-all
]

_HTTP_CODES = {"403", "404", "500", "429", "400"}


def _map_download_reason(reason: str) -> Optional[str]:
    if not reason:
        return None
    r = reason.strip()
    ru = r.upper()
    if ru.startswith("HTTP"):
        code = ru.replace("HTTP", "").strip()
        if code in _HTTP_CODES:
            return f"http_{code}"
        return "http_outro"
    if r == "download_timeout":
        return "download_timeout"
    if ru in ("CONNECTIONERROR", "SSLERROR"):
        return "conexao_instavel"
    return None


def _map_post_reason(reason: str) -> Optional[str]:
    if not reason:
        return None
    r = reason.strip()
    if r == "pdf_disabled":
        return "pdf_disabled"
    if r == "llm_timeout":
        return "llm_timeout"
    if r == "blocked_or_gated":
        return "blocked_or_gated"
    if r == "insufficient_content":
        return "insufficient_content"
    if r == "empty_text":
        return "empty_text"
    return None


def classify_technical_status(approach_records: List[dict]) -> tuple[str, str]:
    """
    Recebe os registros (linhas de decisions_*.jsonl) de TODAS as abordagens
    que visitaram uma URL e decide:
      status_tecnico  ∈ {"processavel", "pendente_tecnico"}
      motivo_tecnico  — motivo predominante quando pendente_tecnico; "" quando
                        processavel.

    Regra: "processavel" se >= 1 abordagem alcançou post_status=="COMPLETED"
    (ou seja, download + extração + classificação de conteúdo concluídos —
    há HTML/texto observável para a especialista avaliar). Caso contrário,
    "pendente_tecnico" — nenhuma abordagem conseguiu produzir conteúdo
    observável para essa URL.
    """
    for rec in approach_records:
        if (rec.get("post_status") or "") == "COMPLETED":
            return "processavel", ""

    # Nenhuma abordagem completou -> agrega motivos e escolhe o predominante
    # pela ordem de prioridade (mais informativo primeiro).
    found: Dict[str, int] = defaultdict(int)
    for rec in approach_records:
        m = _map_post_reason(rec.get("post_reason") or "")
        if not m:
            m = _map_download_reason(rec.get("download_reason") or "")
        if m:
            found[m] += 1

    if not found:
        return "pendente_tecnico", "conteudo_indisponivel"

    for candidate in _REASON_ORDER:
        if candidate in found:
            return "pendente_tecnico", candidate

    # fallback (não deveria ocorrer dado _REASON_ORDER cobrir _map_*)
    return "pendente_tecnico", "conteudo_indisponivel"


# ── Coleta por abordagem ─────────────────────────────────────────────────────

def collect_approach_data(exp_dir: Path) -> Dict[str, dict]:
    """
    Varre o experimento via manifest.json e retorna, por abordagem:
      {
        "decisions":  {url: rec},       # última ocorrência de cada URL
        "downloads":  {url: rec},
        "structured": {url: rec},
      }
    """
    manifest_path = exp_dir / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"[ERRO] manifest.json não encontrado em {exp_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    result: Dict[str, dict] = {}

    for key, info in manifest.get("approaches", {}).items():
        out_dir = Path(info.get("output_dir") or "")
        # output_dir no manifest.json é relativo ao cwd de execução do
        # experimento (raiz do projeto). Resolve relativo ao cwd atual;
        # fallback para o diretório do decisions_csv se não existir.
        if not out_dir.exists():
            csv_path = info.get("decisions_csv")
            if csv_path:
                out_dir = Path(csv_path).parent
        if not out_dir.exists():
            print(f"[POOL-ENR] AVISO: diretório não encontrado para {key}: {out_dir}")
            continue

        dec_path = _find_jsonl(out_dir, "decisions")
        dl_path = _find_jsonl(out_dir, "downloads")
        st_path = _find_jsonl(out_dir, "structured")

        decisions = {r["url"]: r for r in _read_jsonl(dec_path) if r.get("url")} if dec_path else {}
        downloads = {r["url"]: r for r in _read_jsonl(dl_path) if r.get("url")} if dl_path else {}
        structured = {r["url"]: r for r in _read_jsonl(st_path) if r.get("url")} if st_path else {}

        result[key] = {"decisions": decisions, "downloads": downloads, "structured": structured}
        print(f"[POOL-ENR] {key:50s} decisions={len(decisions):5d}  downloads={len(downloads):5d}  structured={len(structured):5d}")

    return result


# ── Formação do pool enriquecido ─────────────────────────────────────────────

def build_enriched_pool(approach_data: Dict[str, dict]) -> List[dict]:
    approach_keys = list(approach_data.keys())

    # url -> {approach: decisions_record}
    url_records: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for key, data in approach_data.items():
        for url, rec in data["decisions"].items():
            # Fora de escopo (idioma) segue a mesma exclusão de build_pool.py.
            if rec.get("in_scope") is False:
                continue
            url_records[url][key] = rec

    pool: List[dict] = []
    seq = 0
    for url, per_approach in url_records.items():
        any_accept = any((rec.get("pre_decision") or "").upper() == "ACCEPT" for rec in per_approach.values())
        if not any_accept:
            continue  # mesmo filtro do pool temático em build_pool.py

        seq += 1
        visited_by = sorted(per_approach.keys())

        # Campos técnicos: primeira abordagem com valor não vazio "vence"
        # (best-effort; original_url/final_url/content_type tendem a
        # concordar entre abordagens quando o download teve sucesso).
        original_url = url
        final_url = ""
        redirected = False
        content_type = ""
        is_pdf = False
        html_path = ""
        for rec in per_approach.values():
            if not final_url and rec.get("final_url"):
                final_url = rec["final_url"]
            if not content_type and rec.get("content_type"):
                content_type = rec["content_type"]
            if rec.get("is_pdf"):
                is_pdf = True
            if str(rec.get("redirected", "")).lower() == "true":
                redirected = True
            if not html_path and rec.get("html_path"):
                html_path = rec["html_path"]

        status_tecnico, motivo_tecnico = classify_technical_status(list(per_approach.values()))

        # Título/trecho: pega da primeira abordagem cujo structured_*.jsonl tenha a URL.
        title, excerpt = "", ""
        for key in visited_by:
            st = approach_data[key]["structured"].get(url)
            if st:
                title = st.get("title") or title
                excerpt = st.get("excerpt") or excerpt
                if title or excerpt:
                    break

        entry: dict = {
            "id": seq,
            "url": url,
            "original_url": original_url,
            "final_url": final_url,
            "redirected": "SIM" if redirected else "NAO",
            "content_type": content_type,
            "is_pdf": "SIM" if is_pdf else "NAO",
            "status_tecnico": status_tecnico,
            "motivo_tecnico": motivo_tecnico,
            "visited_by": "|".join(visited_by),
            "n_approaches": len(visited_by),
            "html_path": html_path,
            "titulo": title,
            "trecho": (excerpt or "")[:300],
        }
        for key in approach_keys:
            rec = per_approach.get(key)
            entry[f"pre_{key}"] = (rec.get("pre_decision") or "") if rec else ""
            entry[f"post_{key}"] = (rec.get("post_decision") or "") if rec else ""

        pool.append(entry)

    pool.sort(key=lambda r: (-r["n_approaches"], r["url"]))
    # Renumera id após ordenação para refletir a ordem final apresentada.
    for i, r in enumerate(pool, start=1):
        r["id"] = i

    return pool, approach_keys


# ── Relatório ────────────────────────────────────────────────────────────────

def print_report(pool: List[dict]) -> None:
    total = len(pool)
    processavel = sum(1 for r in pool if r["status_tecnico"] == "processavel")
    pendente = total - processavel

    motivo_counts: Dict[str, int] = defaultdict(int)
    for r in pool:
        if r["status_tecnico"] == "pendente_tecnico":
            motivo_counts[r["motivo_tecnico"]] += 1

    print("\n" + "=" * 60)
    print("  POOL ENRIQUECIDO — RESUMO")
    print("=" * 60)
    print(f"  Total de URLs no pool temático : {total}")
    print(f"  Processáveis (conteúdo observável): {processavel}")
    print(f"  Pendentes tecnicamente          : {pendente}")
    if motivo_counts:
        print("\n  Motivos técnicos (pendentes):")
        for motivo, n in sorted(motivo_counts.items(), key=lambda kv: -kv[1]):
            print(f"    {motivo:25s} {n:4d}")
    print("=" * 60 + "\n")


# ── Main ─────────────────────────────────────────────────────────────────────

def _write_csv(path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Forma o pool enriquecido para anotação humana e gold standard.")
    p.add_argument("--experiment-dir", required=True, help="Diretório do experimento (ex.: experimento_04).")
    p.add_argument("--output", default="out_eval/pool_gold04", help="Diretório de saída.")
    a = p.parse_args()

    exp_dir = Path(a.experiment_dir)
    if not exp_dir.exists():
        raise SystemExit(f"[ERRO] Diretório não encontrado: {exp_dir}")

    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[POOL-ENR] Experimento: {exp_dir.resolve()}")
    print(f"[POOL-ENR] Lendo artefatos (somente leitura — nada em {exp_dir} é modificado)\n")

    approach_data = collect_approach_data(exp_dir)
    if not approach_data:
        raise SystemExit("[ERRO] Nenhuma abordagem encontrada no experimento.")

    pool, approach_keys = build_enriched_pool(approach_data)
    print_report(pool)

    base_fields = ["id", "url", "original_url", "final_url", "redirected",
                   "content_type", "is_pdf", "status_tecnico", "motivo_tecnico",
                   "visited_by", "n_approaches", "html_path", "titulo", "trecho"]
    decision_fields = []
    for key in approach_keys:
        decision_fields += [f"pre_{key}", f"post_{key}"]
    fieldnames = base_fields + decision_fields

    enriched_csv = out_dir / "pool_enriched.csv"
    _write_csv(enriched_csv, pool, fieldnames)
    print(f"[POOL-ENR] Pool enriquecido (CSV) : {enriched_csv}  ({len(pool)} itens)")

    enriched_jsonl = out_dir / "pool_enriched.jsonl"
    with enriched_jsonl.open("w", encoding="utf-8") as f:
        for r in pool:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[POOL-ENR] Pool enriquecido (JSONL): {enriched_jsonl}")

    processavel = [r for r in pool if r["status_tecnico"] == "processavel"]
    pendente = [r for r in pool if r["status_tecnico"] == "pendente_tecnico"]

    proc_csv = out_dir / "pool_processavel.csv"
    _write_csv(proc_csv, processavel, fieldnames)
    print(f"[POOL-ENR] Processáveis            : {proc_csv}  ({len(processavel)} itens)")

    pend_csv = out_dir / "pool_pendente_tecnico.csv"
    _write_csv(pend_csv, pendente, fieldnames)
    print(f"[POOL-ENR] Pendentes técnicos       : {pend_csv}  ({len(pendente)} itens)")
    print()


if __name__ == "__main__":
    main()
