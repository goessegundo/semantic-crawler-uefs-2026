from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Optional

from bs4 import BeautifulSoup

from .index import InvertedIndex


def _extract_text(html: str) -> tuple[str, str]:
    """Extrai (título, texto_limpo) do HTML de uma página."""
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return "", ""

    for tag in soup(["script", "style", "nav", "header", "footer",
                     "aside", "form", "noscript", "svg"]):
        tag.decompose()

    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else ""

    parts = []
    for tag in soup.find_all(["h1", "h2", "h3", "p", "li", "td", "blockquote"]):
        t = tag.get_text(separator=" ", strip=True)
        if t:
            parts.append(t)

    text = " ".join(parts)
    text = re.sub(r"\s+", " ", text).strip()
    return title, text


class Indexer:
    """
    Constrói um InvertedIndex a partir das saídas do crawler.

    Aceita dois modos de entrada:
      1. decisions CSV + diretório de páginas HTML salvas
      2. Apenas o diretório de páginas HTML (sem CSV)

    Uso:
        indexer = Indexer()
        idx = indexer.build_from_run(
            decisions_csv="out_llm/decisions_XXX.csv",
            pages_dir="out_llm/pages_XXX",
            decision_col="decision_llm",   # coluna de decisão a filtrar
            accepted_only=True,
        )
        idx.save("index.json")
    """

    def build_from_run(
        self,
        decisions_csv: str | Path,
        pages_dir: str | Path,
        decision_col: str = "decision_llm",
        accepted_only: bool = True,
    ) -> InvertedIndex:
        """
        Lê o CSV de decisões, filtra as páginas aceitas e indexa o HTML.

        decisions_csv — caminho para o CSV gerado pelo runner
        pages_dir     — diretório com os HTMLs salvos (--save-pages)
        decision_col  — coluna de decisão a usar como filtro
        accepted_only — se True, indexa só as páginas ACCEPT
        """
        idx = InvertedIndex()
        csv_path = Path(decisions_csv)
        p_dir = Path(pages_dir)

        if not csv_path.exists():
            print(f"[IDX] CSV não encontrado: {csv_path}")
            return idx

        url_to_html: dict[str, Path] = {}
        if p_dir.exists():
            for html_file in sorted(p_dir.glob("page_*.html")):
                url_to_html[html_file.stem] = html_file

        with csv_path.open(newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                url = (row.get("url") or "").strip()
                if not url:
                    continue

                decision = (row.get(decision_col) or "").strip().upper()
                if accepted_only and decision != "ACCEPT":
                    continue

                html_path_field = (row.get("html_path") or "").strip()
                html = ""

                if html_path_field and Path(html_path_field).exists():
                    try:
                        html = Path(html_path_field).read_text(encoding="utf-8", errors="ignore")
                    except Exception:
                        pass

                if not html:
                    stem = f"page_{i:04d}"
                    if stem in url_to_html:
                        try:
                            html = url_to_html[stem].read_text(encoding="utf-8", errors="ignore")
                        except Exception:
                            pass

                if not html:
                    continue

                title, text = _extract_text(html)
                if text.strip():
                    idx.add_document(doc_id=url, text=text, url=url, title=title)

        st = idx.stats()
        print(f"[IDX] Indexação concluída: {st['n_docs']} documentos, {st['n_terms']} termos únicos.")
        return idx

    def build_from_pages_dir(
        self,
        pages_dir: str | Path,
    ) -> InvertedIndex:
        """
        Indexa todos os HTMLs de um diretório, sem CSV de decisões.
        Útil para reindexar páginas já salvas.
        """
        idx = InvertedIndex()
        p_dir = Path(pages_dir)

        for html_file in sorted(p_dir.glob("*.html")):
            try:
                html = html_file.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            title, text = _extract_text(html)
            if text.strip():
                idx.add_document(
                    doc_id=str(html_file),
                    text=text,
                    url=str(html_file),
                    title=title or html_file.name,
                )

        st = idx.stats()
        print(f"[IDX] Indexação concluída: {st['n_docs']} documentos, {st['n_terms']} termos únicos.")
        return idx
