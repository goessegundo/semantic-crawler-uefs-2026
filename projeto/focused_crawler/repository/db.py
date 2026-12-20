from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_DDL = """
CREATE TABLE IF NOT EXISTS pages (
    url             TEXT PRIMARY KEY,
    title           TEXT,
    date            TEXT,
    language        TEXT,
    source_type     TEXT,
    excerpt         TEXT,
    main_text       TEXT,
    score_url       REAL,
    score_page      REAL,
    decision_url    TEXT,
    decision_page   TEXT,
    crawl_depth     INTEGER,
    indexed_at      TEXT,
    mode            TEXT DEFAULT '',
    rep_stem        TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS entities (
    url     TEXT NOT NULL REFERENCES pages(url) ON DELETE CASCADE,
    entity  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS key_sentences (
    url      TEXT NOT NULL REFERENCES pages(url) ON DELETE CASCADE,
    sentence TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_entities_entity ON entities(entity);
CREATE INDEX IF NOT EXISTS idx_entities_url    ON entities(url);
CREATE INDEX IF NOT EXISTS idx_pages_source    ON pages(source_type);
CREATE INDEX IF NOT EXISTS idx_pages_language  ON pages(language);
CREATE INDEX IF NOT EXISTS idx_pages_decision  ON pages(decision_url);
CREATE INDEX IF NOT EXISTS idx_pages_score_url ON pages(score_url);
CREATE INDEX IF NOT EXISTS idx_pages_mode      ON pages(mode);
CREATE INDEX IF NOT EXISTS idx_pages_rep_stem  ON pages(rep_stem);
"""


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return dict(row)


class Repository:
    """
    Repositório SQLite para StructuredRecord.

    Esquema:
      pages         — um registro por URL (campos escalares)
      entities      — relação N:1 com pages (uma linha por entidade TEA)
      key_sentences — relação N:1 com pages (uma linha por sentença-chave)

    Uso:
        repo = Repository("tea_repository.db")
        repo.import_jsonl("structured_XYZ.jsonl")
        results = repo.search(entity="autismo", source_type="academic")
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._con = sqlite3.connect(str(self.path))
        self._con.row_factory = sqlite3.Row
        self._con.execute("PRAGMA foreign_keys = ON")
        self._con.execute("PRAGMA journal_mode = WAL")
        self._con.executescript(_DDL)
        self._con.commit()

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> "Repository":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Inserção
    # ------------------------------------------------------------------

    def upsert(self, rec: Dict[str, Any]) -> None:
        """
        Insere ou atualiza um registro (por URL).
        Aceita dict compatível com StructuredRecord.to_dict().
        """
        url = rec["url"]

        self._con.execute(
            """
            INSERT INTO pages
                (url, title, date, language, source_type, excerpt, main_text,
                 score_url, score_page, decision_url, decision_page,
                 crawl_depth, indexed_at, mode, rep_stem)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(url) DO UPDATE SET
                title=excluded.title,
                date=excluded.date,
                language=excluded.language,
                source_type=excluded.source_type,
                excerpt=excluded.excerpt,
                main_text=excluded.main_text,
                score_url=excluded.score_url,
                score_page=excluded.score_page,
                decision_url=excluded.decision_url,
                decision_page=excluded.decision_page,
                crawl_depth=excluded.crawl_depth,
                indexed_at=excluded.indexed_at,
                mode=excluded.mode,
                rep_stem=excluded.rep_stem
            """,
            (
                url,
                rec.get("title", ""),
                rec.get("date"),
                rec.get("language", ""),
                rec.get("source_type", ""),
                rec.get("excerpt", ""),
                rec.get("main_text", ""),
                rec.get("score_url", 0.0),
                rec.get("score_page", 0.0),
                rec.get("decision_url", "N/A"),
                rec.get("decision_page", "N/A"),
                rec.get("crawl_depth", 0),
                rec.get("indexed_at", ""),
                rec.get("mode", ""),
                rec.get("rep_stem", ""),
            ),
        )

        # Entidades — remove antigas e reinsere
        self._con.execute("DELETE FROM entities WHERE url = ?", (url,))
        for ent in rec.get("ontology_entities", []):
            self._con.execute(
                "INSERT INTO entities (url, entity) VALUES (?,?)", (url, ent)
            )

        # Sentenças-chave — idem
        self._con.execute("DELETE FROM key_sentences WHERE url = ?", (url,))
        for sent in rec.get("key_sentences", []):
            self._con.execute(
                "INSERT INTO key_sentences (url, sentence) VALUES (?,?)", (url, sent)
            )

        self._con.commit()

    def import_jsonl(self, path: str | Path, verbose: bool = True) -> int:
        """
        Importa todos os registros de um arquivo JSONL gerado pelo runner (--extract).
        Retorna o número de registros importados.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"JSONL não encontrado: {path}")

        count = 0
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    self.upsert(rec)
                    count += 1
                except (json.JSONDecodeError, KeyError) as exc:
                    if verbose:
                        print(f"[REPO] Linha ignorada ({exc}): {line[:80]}")
        if verbose:
            print(f"[REPO] Importados {count} registros de {path.name}")
        return count

    # ------------------------------------------------------------------
    # Busca / filtragem
    # ------------------------------------------------------------------

    def search(
        self,
        query: Optional[str] = None,
        entity: Optional[str] = None,
        source_type: Optional[str] = None,
        language: Optional[str] = None,
        decision_url: Optional[str] = None,
        decision_page: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        min_score_url: Optional[float] = None,
        min_score_page: Optional[float] = None,
        top_k: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        Busca páginas com filtros combinados (todos opcionais, AND lógico).

        query        — texto livre: busca em title + excerpt (LIKE)
        entity       — entidade TEA exata (ex.: "autismo", "aba")
        source_type  — "academic" | "government" | "ngo" | "news" | "general"
        language     — "pt" | "en"
        decision_url — "ACCEPT" | "REJECT" | "N/A"
        decision_page— "ACCEPT" | "REJECT" | "N/A"
        date_from    — "YYYY-MM-DD" (inclusive)
        date_to      — "YYYY-MM-DD" (inclusive)
        min_score_url  — score mínimo da avaliação de URL
        min_score_page — score mínimo da avaliação de página

        Retorna lista de dicts com campos de pages + lista de entidades.
        """
        conditions: List[str] = []
        params: List[Any] = []

        if entity:
            conditions.append(
                "p.url IN (SELECT url FROM entities WHERE entity = ?)"
            )
            params.append(entity.lower())

        if query:
            pattern = f"%{query}%"
            conditions.append("(p.title LIKE ? OR p.excerpt LIKE ? OR p.main_text LIKE ?)")
            params.extend([pattern, pattern, pattern])

        if source_type:
            conditions.append("p.source_type = ?")
            params.append(source_type)

        if language:
            conditions.append("p.language = ?")
            params.append(language)

        if decision_url:
            conditions.append("p.decision_url = ?")
            params.append(decision_url.upper())

        if decision_page:
            conditions.append("p.decision_page = ?")
            params.append(decision_page.upper())

        if date_from:
            conditions.append("p.date >= ?")
            params.append(date_from)

        if date_to:
            conditions.append("p.date <= ?")
            params.append(date_to)

        if min_score_url is not None:
            conditions.append("p.score_url >= ?")
            params.append(min_score_url)

        if min_score_page is not None:
            conditions.append("p.score_page >= ?")
            params.append(min_score_page)

        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        sql = f"""
            SELECT p.*
            FROM pages p
            {where}
            ORDER BY p.score_url DESC, p.score_page DESC
            LIMIT ?
        """
        params.append(top_k)

        rows = self._con.execute(sql, params).fetchall()

        results = []
        for row in rows:
            d = _row_to_dict(row)
            ents = self._con.execute(
                "SELECT entity FROM entities WHERE url = ?", (d["url"],)
            ).fetchall()
            sents = self._con.execute(
                "SELECT sentence FROM key_sentences WHERE url = ?", (d["url"],)
            ).fetchall()
            d["ontology_entities"] = [r["entity"] for r in ents]
            d["key_sentences"] = [r["sentence"] for r in sents]
            results.append(d)

        return results

    # ------------------------------------------------------------------
    # Estatísticas
    # ------------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        """Retorna estatísticas agregadas do repositório."""
        total = self._con.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
        by_source = {
            r["source_type"]: r["cnt"]
            for r in self._con.execute(
                "SELECT source_type, COUNT(*) AS cnt FROM pages GROUP BY source_type ORDER BY cnt DESC"
            ).fetchall()
        }
        by_language = {
            r["language"]: r["cnt"]
            for r in self._con.execute(
                "SELECT language, COUNT(*) AS cnt FROM pages GROUP BY language ORDER BY cnt DESC"
            ).fetchall()
        }
        by_decision = {
            r["decision_url"]: r["cnt"]
            for r in self._con.execute(
                "SELECT decision_url, COUNT(*) AS cnt FROM pages GROUP BY decision_url ORDER BY cnt DESC"
            ).fetchall()
        }
        top_entities = self._con.execute(
            """
            SELECT entity, COUNT(*) AS cnt
            FROM entities
            GROUP BY entity
            ORDER BY cnt DESC
            LIMIT 20
            """
        ).fetchall()
        avg_score = self._con.execute(
            "SELECT AVG(score_url), AVG(score_page) FROM pages"
        ).fetchone()

        return {
            "total_pages": total,
            "by_source_type": by_source,
            "by_language": by_language,
            "by_decision_url": by_decision,
            "top_entities": [(r["entity"], r["cnt"]) for r in top_entities],
            "avg_score_url": round(avg_score[0] or 0.0, 4),
            "avg_score_page": round(avg_score[1] or 0.0, 4),
        }

    # ------------------------------------------------------------------
    # Exportação
    # ------------------------------------------------------------------

    def export_jsonl(self, path: str | Path, **filters) -> int:
        """Exporta resultados filtrados para JSONL. Aceita os mesmos kwargs de search()."""
        path = Path(path)
        results = self.search(**filters, top_k=999_999)
        with path.open("w", encoding="utf-8") as f:
            for rec in results:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return len(results)

    def export_csv(self, path: str | Path, **filters) -> int:
        """Exporta campos escalares para CSV. Aceita os mesmos kwargs de search()."""
        import csv
        results = self.search(**filters, top_k=999_999)
        if not results:
            return 0
        scalar_keys = [
            k for k in results[0]
            if k not in ("ontology_entities", "key_sentences")
        ]
        path = Path(path)
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=scalar_keys + ["entities_csv"])
            w.writeheader()
            for rec in results:
                row = {k: rec[k] for k in scalar_keys}
                row["entities_csv"] = "|".join(rec.get("ontology_entities", []))
                w.writerow(row)
        return len(results)
