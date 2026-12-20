"""
Testes da Etapa 4 — descoberta de links e proveniência (discovery).
"""

from __future__ import annotations

from focused_crawler.discovery import (
    canonicalize,
    extract_link_records,
    LinkRecord,
    ProvenanceStore,
)


# ---------------------------------------------------------------------------
# Canonicalização
# ---------------------------------------------------------------------------

def test_canonicalize_defrag_host_porta():
    assert canonicalize("HTTP://Example.COM:80/Path?q=1#frag") == "http://example.com/Path?q=1"
    assert canonicalize("https://Example.com:443/a") == "https://example.com/a"
    assert canonicalize("https://ex.org/a#secao") == "https://ex.org/a"
    # query preservada; path preservado
    assert canonicalize("https://ex.org/x?b=2") == "https://ex.org/x?b=2"


# ---------------------------------------------------------------------------
# Extração de links com contexto
# ---------------------------------------------------------------------------

def test_extract_link_records_preserva_ancora_e_contexto():
    html = (
        "<html><head><title>Pagina Fonte</title></head><body>"
        '<p>Veja sobre <a href="/autismo" title="TEA">o autismo</a> aqui.</p>'
        '<div><a href="https://ex.org/x">externo</a></div>'
        "</body></html>"
    )
    title, recs = extract_link_records(html, "https://site.org/base/", 0)
    assert title == "Pagina Fonte"

    by = {r.target_url: r for r in recs}
    assert "https://site.org/autismo" in by
    a = by["https://site.org/autismo"]
    assert a.anchor_text == "o autismo"
    assert a.link_title == "TEA"
    assert "Veja sobre" in a.surrounding_text
    assert a.source_title == "Pagina Fonte"
    assert a.source_depth == 0 and a.target_depth == 1

    assert "https://ex.org/x" in by  # link absoluto externo


def test_extract_link_records_ignora_boilerplate():
    html = (
        "<html><head><title>Fonte</title></head><body>"
        '<nav><a href="/menu-home">Início</a><a href="/menu-busca">Buscar</a></nav>'
        '<header><a href="/topo">Topo</a></header>'
        '<article><p>Sobre <a href="/autismo-conteudo">autismo</a> aqui.</p></article>'
        '<footer><a href="/rodape">Rodapé</a></footer>'
        "</body></html>"
    )
    title, recs = extract_link_records(html, "https://site.org/base/", 0)
    urls = {r.target_url for r in recs}
    assert title == "Fonte"
    assert "https://site.org/autismo-conteudo" in urls   # conteúdo: mantido
    assert "https://site.org/menu-home" not in urls       # nav: removido
    assert "https://site.org/menu-busca" not in urls
    assert "https://site.org/topo" not in urls            # header: removido
    assert "https://site.org/rodape" not in urls          # footer: removido


# ---------------------------------------------------------------------------
# Proveniência agregada
# ---------------------------------------------------------------------------

def test_provenance_store_agrega_evidencias():
    store = ProvenanceStore()
    store.add_seed("https://s/seed", "âncora da seed")

    for i in range(4):
        lr = LinkRecord(
            target_url="https://s/t",
            source_url=f"https://s/src{i}",
            source_title=f"Titulo {i}",
            source_depth=0,
            target_depth=1,
            anchor_text=f"ancora{i}",
            surrounding_text=f"contexto{i}",
        )
        store.add_link(lr, ["https://s/seed"])

    ctx = store.context_for("https://s/t", 1)
    assert ctx.discovery_count == 4
    assert ctx.min_depth == 1
    assert "https://s/seed" in ctx.seed_origins
    # agregação para pré-classificação: no máximo 3 âncoras/contextos
    assert len(ctx.anchor_text().split(" | ")) == 3
    assert len(ctx.surrounding_text()) > 0


def test_provenance_seed_min_depth_zero():
    store = ProvenanceStore()
    store.add_seed("https://s/seed", None)
    ctx = store.context_for("https://s/seed", 0)
    assert ctx.min_depth == 0
    assert "https://s/seed" in ctx.seed_origins
