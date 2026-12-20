#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
FASE 1 (etapa definitiva corrigida) — download único global do pool completo +
snapshot persistido em disco, para que as 13 abordagens (fase 2,
classify_pool_snapshot.py) classifiquem exatamente o MESMO texto, sem
depender de janelas de download separadas por representativo.

Motivação: a execução complementar anterior (classify_pool_content.py, 4
execuções separadas — onto/scholar/geral/ontologia) baixou o pool de forma
independente em cada execução, gerando pequenas divergências de conteúdo
entre representativos (auditado: 13/408 URLs com download OK em uma execução
e falho em outra, por instabilidade transitória de servidores externos). Esta
fase elimina essa fonte de variação: download único, um único veredito de
processabilidade, compartilhado por todas as abordagens.

NÃO chama nenhum classificador de URL/pré-download (não há pre_decision, não
há decisão temática nesta fase — só download + extração + veredito de
suficiência de conteúdo). NÃO altera classify_pool_content.py, o
experimento_04 original, a execução complementar já concluída, nem qualquer
planilha de anotação.

PDF: por padrão (--enable-pdf-text omitido) o texto de PDF NÃO é extraído —
o snapshot salva os bytes brutos do PDF por proveniência, mas marca
processable=false, reason="pdf_disabled" (mesma semântica de
PageClassifier.classify() usada no resto do projeto). Passe --enable-pdf-text
para também extrair texto de PDF nesta fase (uso exploratório, muda o
resultado apenas se usado explicitamente).

Saídas em --snapshot-dir:
  manifest_snapshot.json   — proveniência da fase 1 (contagens, timestamps, args)
  snapshot_index.jsonl     — 1 registro por URL: url, original_url, final_url,
                             redirected, content_type, is_pdf, content_length,
                             http_status, download_status, download_reason,
                             download_ms, processable, reason, clean_text_chars,
                             language, text_sha256, html_path, text_path
  pages/NNNN.html          — HTML bruto (quando baixado e não é PDF)
  pages/NNNN.pdf           — bytes crus do PDF (quando is_pdf e baixado)
  pages/NNNN.txt           — texto limpo extraído (quando clean_text_chars > 0)

Uso:
  python build_pool_snapshot.py \
    --pool-csv out_eval/pool_gold04/pool_enriched.csv \
    --download-timeout 10 \
    --snapshot-dir experimento_04_pool_content_snapshot
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from focused_crawler import downloader
from focused_crawler.discovery import canonicalize
from focused_crawler import textproc
from focused_crawler.textproc import extract_clean_text, extract_pdf_text, detect_language


def assess_content_snapshot(clean_text: str, enforce_min_chars: bool):
    """
    Mesma lógica de textproc.assess_content(), com uma diferença opcional:
    quando enforce_min_chars=False (--disable-min-content-chars), o filtro de
    tamanho mínimo (MIN_CONTENT_CHARS=200) é PULADO — texto não vazio e sem
    padrão de bloqueio detectado é considerado processable=true,
    independentemente do tamanho. Decisão metodológica: o tamanho do texto é
    registrado como metadado (clean_text_chars), mas não usado para impedir a
    classificação — quem decide relevância/irrelevância é o classificador, não
    um limiar externo de caracteres.

    Reaproveita textproc._BLOCKER_PATTERNS (mesma regex de detecção de
    CAPTCHA/login/paywall usada no resto do projeto) e textproc.MIN_CONTENT_CHARS
    (quando enforce_min_chars=True) — NÃO duplica a lógica, apenas reusa os
    mesmos objetos do módulo compartilhado, sem alterá-lo. runner.py,
    classify_pool_content.py e o restante do projeto continuam usando
    textproc.assess_content() original (MIN_CONTENT_CHARS sempre aplicado),
    inalterados.

    Retorna (processable, reason) — mesmos valores de reason que
    textproc.assess_content(): "empty_text", "blocked_or_gated",
    "insufficient_content" (só quando enforce_min_chars=True), ou (True, None).
    """
    text = (clean_text or "").strip()
    if not text:
        return False, "empty_text"
    if textproc._BLOCKER_PATTERNS.search(text[:3000]):
        return False, "blocked_or_gated"
    if enforce_min_chars and len(text) < textproc.MIN_CONTENT_CHARS:
        return False, "insufficient_content"
    return True, None


# ── Leitura do pool (mesma convenção de classify_pool_content.py) ───────────

def load_pool_urls(pool_csv: str) -> List[str]:
    """Lê a coluna 'url' de qualquer CSV que a tenha, deduplicando e
    preservando a ordem. Não olha nenhuma outra coluna (nenhum filtro por
    pre_decision ou status técnico prévio)."""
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


# ── Construção do snapshot ───────────────────────────────────────────────────

def build_snapshot(urls: List[str], snapshot_dir: Path, download_timeout: float,
                    enable_pdf_text: bool, enforce_min_chars: bool = True) -> dict:
    pages_dir = snapshot_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    index_path = snapshot_dir / "snapshot_index.jsonl"

    n_download_ok = 0
    n_processable = 0
    reason_counts: dict = {}

    with index_path.open("w", encoding="utf-8") as idxf:
        for i, url in enumerate(urls, 1):
            print(f"[SNAPSHOT] ({i}/{len(urls)}) {url}")
            dl = downloader.download(url, timeout_s=download_timeout)

            entry = {
                "id": i,
                "url": url,
                "original_url": url,
                "final_url": dl.final_url or "",
                "redirected": bool(dl.final_url and canonicalize(dl.final_url) != canonicalize(url)),
                "content_type": dl.content_type or "",
                "is_pdf": bool(dl.is_pdf),
                "content_length": dl.content_length,
                "http_status": dl.http_status,
                "download_status": dl.download_status,
                "download_reason": dl.error_type or "",
                "download_ms": dl.download_ms,
                "processable": False,
                "reason": None,
                "clean_text_chars": 0,
                "language": "",
                "text_sha256": None,
                "html_path": "",
                "text_path": "",
            }

            def _bump(reason: str) -> None:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1

            if dl.download_status != "COMPLETED":
                entry["reason"] = dl.error_type or "download_failed"
                _bump(entry["reason"])
                idxf.write(json.dumps(entry, ensure_ascii=False) + "\n")
                continue

            n_download_ok += 1
            seq = f"{i:04d}"

            if dl.is_pdf:
                if dl.raw_bytes:
                    pdf_path = pages_dir / f"{seq}.pdf"
                    pdf_path.write_bytes(dl.raw_bytes)
                    entry["html_path"] = str(pdf_path)

                if not enable_pdf_text:
                    entry["reason"] = "pdf_disabled"
                    _bump(entry["reason"])
                    idxf.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    continue

                clean, pdf_error = extract_pdf_text(dl.raw_bytes or b"")
                if pdf_error:
                    entry["reason"] = pdf_error
                    entry["clean_text_chars"] = clean.clean_chars
                    _bump(entry["reason"])
                    idxf.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    continue
                processable, reason = assess_content_snapshot(clean.text, enforce_min_chars)
                if not processable and reason == "empty_text":
                    reason = "pdf_no_extractable_text"
            else:
                html_path = pages_dir / f"{seq}.html"
                html_path.write_text(dl.html or "", encoding="utf-8")
                entry["html_path"] = str(html_path)
                clean = extract_clean_text(dl.html or "")
                processable, reason = assess_content_snapshot(clean.text, enforce_min_chars)

            entry["clean_text_chars"] = clean.clean_chars
            if clean.clean_chars > 0:
                text_path = pages_dir / f"{seq}.txt"
                text_path.write_text(clean.text, encoding="utf-8")
                entry["text_path"] = str(text_path)
                entry["text_sha256"] = hashlib.sha256(clean.text.encode("utf-8")).hexdigest()
                entry["language"] = detect_language(clean.text)

            entry["processable"] = bool(processable)
            entry["reason"] = reason
            if processable:
                n_processable += 1
            else:
                _bump(reason)

            idxf.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return {
        "n_urls": len(urls),
        "n_download_ok": n_download_ok,
        "n_processable": n_processable,
        "n_pendente": len(urls) - n_processable,
        "reason_counts": reason_counts,
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="Fase 1 (etapa definitiva): download único global + snapshot persistido em disco."
    )
    p.add_argument("--pool-csv", required=True, help="CSV com coluna 'url' (ex.: pool_enriched.csv).")
    p.add_argument("--snapshot-dir", required=True, help="Diretório de saída do snapshot.")
    p.add_argument("--download-timeout", type=float, default=10.0)
    p.add_argument("--enable-pdf-text", action="store_true",
                    help="Extrai texto de PDF nesta fase (default: desabilitado — PDF vira "
                         "processable=false, reason=pdf_disabled, sem extrair texto).")
    p.add_argument("--disable-min-content-chars", action="store_true",
                    help="Desabilita o filtro de tamanho mínimo de texto (MIN_CONTENT_CHARS=200) "
                         "como critério de processabilidade. Default (flag omitida): comportamento "
                         "antigo preservado — texto com menos de 200 caracteres vira "
                         "processable=false, reason=insufficient_content, IDÊNTICO ao restante do "
                         "projeto (runner.py, classify_pool_content.py, textproc.assess_content). "
                         "Com a flag: texto não vazio e sem bloqueio detectado é processable=true "
                         "independentemente do tamanho — clean_text_chars continua registrado como "
                         "metadado, mas deixa de ser critério de exclusão; a decisão de "
                         "relevância/irrelevância passa a ser sempre do classificador.")
    a = p.parse_args()

    snapshot_dir = Path(a.snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    urls = load_pool_urls(a.pool_csv)
    print(f"[SNAPSHOT] {len(urls)} URLs únicas lidas de {a.pool_csv}")

    enforce_min_chars = not a.disable_min_content_chars
    print(f"[SNAPSHOT] Filtro de tamanho mínimo (MIN_CONTENT_CHARS=200): "
          f"{'ATIVO' if enforce_min_chars else 'DESABILITADO (--disable-min-content-chars)'}")

    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    stats = build_snapshot(urls, snapshot_dir, a.download_timeout, a.enable_pdf_text, enforce_min_chars)
    finished_at = time.strftime("%Y-%m-%dT%H:%M:%S")

    manifest = {
        "snapshot_dir": str(snapshot_dir.resolve()),
        "pool_csv": str(Path(a.pool_csv).resolve()),
        "download_timeout": a.download_timeout,
        "enable_pdf_text": a.enable_pdf_text,
        "enforce_min_content_chars": enforce_min_chars,
        "min_content_chars_value": textproc.MIN_CONTENT_CHARS if enforce_min_chars else None,
        "started_at": started_at,
        "finished_at": finished_at,
        **stats,
    }
    (snapshot_dir / "manifest_snapshot.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n{'='*60}")
    print(f"[SNAPSHOT] Concluído: {stats['n_urls']} URLs, "
          f"{stats['n_download_ok']} download OK, "
          f"{stats['n_processable']} processable, "
          f"{stats['n_pendente']} PENDENTE")
    print(f"[SNAPSHOT] manifest_snapshot.json e snapshot_index.jsonl em: {snapshot_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
