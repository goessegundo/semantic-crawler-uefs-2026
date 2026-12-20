"""
E2E-6-hardening (correção de main_text) — prova, sem rede/API, que o texto
limpo extraído de uma página é preservado INTEGRALMENTE em main_text, sem
nenhum truncamento artificial por número de caracteres, do extrator até o
Repository SQLite:

    texto_limpo_completo -> structured JSONL completo -> SQLite completo

Cobre textos de ~20.000 e ~100.000 caracteres, comparando tamanho E
conteúdo (não só len()), incluindo o primeiro e o último trecho do texto
original.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from focused_crawler.extraction.extractor import StructuredExtractor
from focused_crawler.repository import Repository


def _html_with_long_text(n_chars: int) -> str:
    """Gera um HTML cujo texto limpo (após remoção de boilerplate/tags) tem
    aproximadamente n_chars caracteres, com marcadores únicos no início e
    no fim do corpo para permitir checagem de integridade posicional."""
    start_marker = "INICIO_MARCADOR_" + "A" * 40
    end_marker = "FIM_MARCADOR_" + "Z" * 40
    filler_unit = "autismo TEA intervencao diagnostico precoce terapia. "
    n_filler = max(0, n_chars - len(start_marker) - len(end_marker) - 2)
    n_repeats = (n_filler // len(filler_unit)) + 1
    body_text = start_marker + " " + (filler_unit * n_repeats)[:n_filler] + " " + end_marker
    return f"<html><head><title>Pagina longa</title></head><body><article><p>{body_text}</p></article></body></html>"


def _extract_record(n_chars: int):
    extractor = StructuredExtractor()
    html = _html_with_long_text(n_chars)
    rec = extractor.extract(
        html=html, url="http://d/longa", depth=0,
        score_url=0.9, decision_url="ACCEPT",
        score_page=0.9, decision_page="ACCEPT",
    )
    assert rec is not None
    return rec


def _roundtrip_via_jsonl_e_sqlite(rec, tmp_path):
    jsonl_path = tmp_path / "structured_test.jsonl"
    jsonl_path.write_text(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n", encoding="utf-8")

    with jsonl_path.open(encoding="utf-8") as f:
        row_from_jsonl = json.loads(f.readline())

    db_path = tmp_path / "test_repo.db"
    with Repository(db_path) as repo:
        repo.import_jsonl(jsonl_path, verbose=False)

    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    row_from_sqlite = con.execute(
        "SELECT main_text FROM pages WHERE url = ?", (rec.url,)
    ).fetchone()
    con.close()
    return row_from_jsonl, row_from_sqlite


def test_texto_20000_caracteres_preservado_integralmente(tmp_path):
    rec = _extract_record(20_000)
    texto_extraido = rec.main_text
    assert len(texto_extraido) >= 20_000 - 5   # tolerância mínima da geração do filler

    row_jsonl, row_sqlite = _roundtrip_via_jsonl_e_sqlite(rec, tmp_path)

    assert len(texto_extraido) == len(row_jsonl["main_text"])
    assert len(texto_extraido) == len(row_sqlite["main_text"])
    assert texto_extraido == row_jsonl["main_text"]
    assert texto_extraido == row_sqlite["main_text"]

    assert "INICIO_MARCADOR_" in texto_extraido[:200]
    assert "FIM_MARCADOR_" in texto_extraido[-200:]
    assert "INICIO_MARCADOR_" in row_sqlite["main_text"][:200]
    assert "FIM_MARCADOR_" in row_sqlite["main_text"][-200:]


def test_texto_100000_caracteres_preservado_integralmente(tmp_path):
    rec = _extract_record(100_000)
    texto_extraido = rec.main_text
    assert len(texto_extraido) >= 100_000 - 5

    row_jsonl, row_sqlite = _roundtrip_via_jsonl_e_sqlite(rec, tmp_path)

    assert len(texto_extraido) == len(row_jsonl["main_text"])
    assert len(texto_extraido) == len(row_sqlite["main_text"])
    assert texto_extraido == row_jsonl["main_text"]
    assert texto_extraido == row_sqlite["main_text"]

    assert "INICIO_MARCADOR_" in texto_extraido[:200]
    assert "FIM_MARCADOR_" in texto_extraido[-200:]
    assert "INICIO_MARCADOR_" in row_sqlite["main_text"][:200]
    assert "FIM_MARCADOR_" in row_sqlite["main_text"][-200:]


def test_texto_curto_nao_e_afetado_pela_remocao_do_teto():
    """Regressão: textos curtos (bem abaixo do antigo teto de 5000)
    continuam preservados integralmente, sem qualquer padding/corte."""
    rec = _extract_record(500)
    assert len(rec.main_text) < 5000
    assert "INICIO_MARCADOR_" in rec.main_text
    assert rec.main_text.rstrip().endswith("FIM_MARCADOR_" + "Z" * 40)


def test_excerpt_continua_limitado_a_300_apos_a_correcao():
    """excerpt (preview curto) NÃO foi alterado por esta correção — só
    main_text deixou de ser truncado."""
    rec = _extract_record(20_000)
    assert len(rec.excerpt) <= 300


def test_max_text_chars_nao_existe_mais_como_atributo():
    """MAX_TEXT_CHARS removido (não recalibrado para outro valor) — o
    teto de main_text não existe mais, por decisão metodológica, não é um
    parâmetro a ser ajustado."""
    assert not hasattr(StructuredExtractor, "MAX_TEXT_CHARS")


def test_max_key_sentences_e_max_excerpt_chars_preservados():
    assert StructuredExtractor.MAX_KEY_SENTENCES == 5
    assert StructuredExtractor.MAX_EXCERPT_CHARS == 300
