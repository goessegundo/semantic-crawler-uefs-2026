"""
Testes da integração do Repository SQLite em crawl_massive.py
(`_import_repository`). Valida a menor integração segura proposta na
sessão de preparação da execução definitiva: formar repository.db a
partir de structured_<rid>.jsonl já produzido por --extract, sem
chamada LLM adicional, e sem duplicar registros em reimportações
(resume). Não realiza rede.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import crawl_massive


def _write_jsonl(path: Path, recs: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _rec(url: str, **overrides) -> dict:
    base = dict(
        url=url, title="t", date=None, language="pt", source_type="ngo",
        excerpt="e", main_text="m", ontology_entities=["autismo"],
        key_sentences=["s"], score_url=0.9, score_page=0.9,
        decision_url="ACCEPT", decision_page="ACCEPT", crawl_depth=0,
        indexed_at="2026-08-24T00:00:00", mode="llm", rep_stem="geral",
    )
    base.update(overrides)
    return base


def test_import_repository_cria_db_com_registros(tmp_path):
    jsonl = tmp_path / "structured_1.jsonl"
    _write_jsonl(jsonl, [_rec("http://d/a"), _rec("http://d/b")])

    db_path = crawl_massive._import_repository(str(tmp_path), str(jsonl))
    assert db_path == str(tmp_path / "repository.db")
    assert Path(db_path).exists()

    con = sqlite3.connect(db_path)
    assert con.execute("SELECT COUNT(*) FROM pages").fetchone()[0] == 2


def test_import_repository_e_idempotente_em_reimportacao(tmp_path):
    jsonl = tmp_path / "structured_1.jsonl"
    _write_jsonl(jsonl, [_rec("http://d/a"), _rec("http://d/b")])

    db_path1 = crawl_massive._import_repository(str(tmp_path), str(jsonl))
    db_path2 = crawl_massive._import_repository(str(tmp_path), str(jsonl))
    assert db_path1 == db_path2

    con = sqlite3.connect(db_path1)
    assert con.execute("SELECT COUNT(*) FROM pages").fetchone()[0] == 2  # sem duplicar


def test_import_repository_apos_resume_absorve_novas_linhas_sem_duplicar(tmp_path):
    """Simula resume: o mesmo structured_<rid>.jsonl (modo append) ganha
    novas linhas entre duas chamadas — reimportação deve refletir só o
    crescimento real, sem duplicar as já existentes."""
    jsonl = tmp_path / "structured_1.jsonl"
    _write_jsonl(jsonl, [_rec("http://d/a")])
    crawl_massive._import_repository(str(tmp_path), str(jsonl))

    with jsonl.open("a", encoding="utf-8") as f:
        f.write(json.dumps(_rec("http://d/b"), ensure_ascii=False) + "\n")
    db_path = crawl_massive._import_repository(str(tmp_path), str(jsonl))

    con = sqlite3.connect(db_path)
    n = con.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
    assert n == 2
    urls = {r[0] for r in con.execute("SELECT url FROM pages").fetchall()}
    assert urls == {"http://d/a", "http://d/b"}


def test_import_repository_sem_jsonl_nao_falha(tmp_path):
    assert crawl_massive._import_repository(str(tmp_path), None) is None
    assert crawl_massive._import_repository(str(tmp_path), str(tmp_path / "inexistente.jsonl")) is None
    assert not (tmp_path / "repository.db").exists()


def test_import_repository_com_piloto_real_47_linhas(tmp_path):
    """Reusa o JSONL real do piloto (coleta_piloto_150) — mesma validação
    offline já feita manualmente, agora coberta por teste automatizado."""
    jsonl = Path("coleta_piloto_150/structured_1787542836188.jsonl")
    assert jsonl.exists()
    n_lines = sum(1 for line in jsonl.open(encoding="utf-8") if line.strip())

    db_path = crawl_massive._import_repository(str(tmp_path), str(jsonl))
    con = sqlite3.connect(db_path)
    n_pages = con.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
    con.close()
    assert n_pages == n_lines == 47


def test_max_api_cost_mapeia_para_completed_no_codigo_fonte():
    """E2E-6, item 16: max_api_cost é conclusão planejada (orçamento
    financeiro atingido), deve mapear para status=COMPLETED no manifest —
    mesma tabela de queue_empty/max_urls. Regressão leve por inspeção de
    código-fonte (a lógica está inline em main(), não extraída em função
    testável isoladamente) — protege contra remoção acidental do valor da
    tupla em uma futura edição de crawl_massive.py."""
    import re
    src = Path(crawl_massive.__file__).read_text(encoding="utf-8")
    m = re.search(r'stop_reason"\)\s+in\s+\(([^)]*)\)', src)
    assert m is not None, "bloco de mapeamento stop_reason -> status não encontrado"
    completed_tuple = m.group(1)
    for reason in ("queue_empty", "max_urls", "max_api_cost"):
        assert f'"{reason}"' in completed_tuple
