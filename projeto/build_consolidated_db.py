#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Consolida os repository.db de todas as abordagens em um único banco SQLite.

Adiciona coluna 'abordagem' em cada tabela para identificar a origem.
Não modifica os bancos originais.

Uso:
  python build_consolidated_db.py --experiment-dir experimento_03 --output consolidated.db
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


CREATE_PAGES = """
CREATE TABLE IF NOT EXISTS pages (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    abordagem     TEXT,
    url           TEXT,
    title         TEXT,
    date          TEXT,
    language      TEXT,
    source_type   TEXT,
    excerpt       TEXT,
    main_text     TEXT,
    score_url     REAL,
    score_page    REAL,
    decision_url  TEXT,
    decision_page TEXT,
    crawl_depth   INTEGER,
    indexed_at    TEXT,
    mode          TEXT,
    rep_stem      TEXT
)
"""

CREATE_ENTITIES = """
CREATE TABLE IF NOT EXISTS entities (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    abordagem TEXT,
    url       TEXT,
    entity    TEXT
)
"""

CREATE_KEY_SENTENCES = """
CREATE TABLE IF NOT EXISTS key_sentences (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    abordagem TEXT,
    url       TEXT,
    sentence  TEXT
)
"""

CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_pages_url       ON pages(url)",
    "CREATE INDEX IF NOT EXISTS idx_pages_abordagem ON pages(abordagem)",
    "CREATE INDEX IF NOT EXISTS idx_pages_decision  ON pages(decision_url)",
    "CREATE INDEX IF NOT EXISTS idx_entities_url    ON entities(url)",
    "CREATE INDEX IF NOT EXISTS idx_ks_url          ON key_sentences(url)",
]


def find_dbs(exp_dir: Path, manifest_path: Path) -> list[tuple[str, Path]]:
    """Retorna [(label, db_path)] na ordem do manifest (ou por glob)."""
    results = []
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, info in manifest.get("approaches", {}).items():
            db = Path(info.get("output_dir", "")) / "repository.db"
            if db.exists():
                results.append((key, db))
    if not results:
        for db in sorted(exp_dir.rglob("repository.db")):
            label = db.parent.name
            results.append((label, db))
    return results


def import_db(src: sqlite3.Connection, dst: sqlite3.Connection, label: str) -> dict:
    counts = {}

    # ── pages ────────────────────────────────────────────────────────────────
    # Descobre colunas disponíveis (schema pode variar entre versões)
    cols_available = [c[1] for c in src.execute("PRAGMA table_info(pages)").fetchall()]
    target_cols = ["url","title","date","language","source_type","excerpt","main_text",
                   "score_url","score_page","decision_url","decision_page","crawl_depth",
                   "indexed_at","mode","rep_stem"]
    select_cols = [c if c in cols_available else "NULL" for c in target_cols]
    rows = src.execute(f"SELECT {','.join(select_cols)} FROM pages").fetchall()
    placeholders = ",".join(["?"] * (len(target_cols) + 1))
    dst.executemany(
        f"INSERT INTO pages (abordagem,{','.join(target_cols)}) VALUES ({placeholders})",
        [(label,) + r for r in rows],
    )
    counts["pages"] = len(rows)

    # ── entities ─────────────────────────────────────────────────────────────
    rows = src.execute("SELECT url,entity FROM entities").fetchall()
    dst.executemany(
        "INSERT INTO entities (abordagem,url,entity) VALUES (?,?,?)",
        [(label,) + r for r in rows],
    )
    counts["entities"] = len(rows)

    # ── key_sentences ─────────────────────────────────────────────────────────
    rows = src.execute("SELECT url,sentence FROM key_sentences").fetchall()
    dst.executemany(
        "INSERT INTO key_sentences (abordagem,url,sentence) VALUES (?,?,?)",
        [(label,) + r for r in rows],
    )
    counts["key_sentences"] = len(rows)

    return counts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment-dir", default="experimento_03")
    p.add_argument("--output", default="consolidated.db")
    a = p.parse_args()

    exp_dir = Path(a.experiment_dir)
    out_path = Path(a.output)

    if out_path.exists():
        out_path.unlink()
        print(f"[CONSOLIDADO] Banco anterior removido: {out_path}")

    dbs = find_dbs(exp_dir, exp_dir / "manifest.json")
    if not dbs:
        raise SystemExit(f"[ERRO] Nenhum repository.db encontrado em {exp_dir}")

    dst = sqlite3.connect(out_path)
    dst.execute("PRAGMA journal_mode=WAL")
    dst.execute(CREATE_PAGES)
    dst.execute(CREATE_ENTITIES)
    dst.execute(CREATE_KEY_SENTENCES)

    total_pages = 0
    for label, db_path in dbs:
        src = sqlite3.connect(db_path)
        counts = import_db(src, dst, label)
        src.close()
        total_pages += counts["pages"]
        print(f"  {label:50s}  pages={counts['pages']:4d}  "
              f"entities={counts['entities']:5d}  "
              f"key_sentences={counts['key_sentences']:4d}")

    for idx in CREATE_INDEXES:
        dst.execute(idx)

    dst.commit()
    dst.close()

    size_kb = out_path.stat().st_size // 1024
    print(f"\n[CONSOLIDADO] Salvo: {out_path.resolve()}")
    print(f"[CONSOLIDADO] Abordagens: {len(dbs)}  |  Total pages: {total_pages}  |  Tamanho: {size_kb} KB")


if __name__ == "__main__":
    main()
