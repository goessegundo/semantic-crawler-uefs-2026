#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Interface gráfica de consulta ao repositório consolidado do focused crawler TEA.

Execução:
  streamlit run app_consulta.py
"""

import sqlite3
from pathlib import Path

import streamlit as st

# ── Configuração da página ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Repositório TEA — Focused Crawler",
    page_icon="🔍",
    layout="wide",
)

DB_PATH = Path(__file__).parent / "consolidated.db"

ABORDAGEM_LABELS = {
    "onto":                                        "Ontologia ADAR",
    "llm_gemini_representativo_google_scholar":    "Gemini · Google Scholar",
    "llm_gemini_representativo_google_geral":      "Gemini · Google Geral",
    "llm_gemini_representativo_ontologia":         "Gemini · Ontologia",
    "llm_deepseek_representativo_google_scholar":  "DeepSeek · Google Scholar",
    "llm_deepseek_representativo_google_geral":    "DeepSeek · Google Geral",
    "llm_deepseek_representativo_ontologia":       "DeepSeek · Ontologia",
    "llm_ollama_gemma2_representativo_google_scholar": "Ollama/gemma2 · Google Scholar",
    "llm_ollama_gemma2_representativo_google_geral":   "Ollama/gemma2 · Google Geral",
    "llm_ollama_gemma2_representativo_ontologia":      "Ollama/gemma2 · Ontologia",
    "emb_representativo_google_scholar":           "Embedding · Google Scholar",
    "emb_representativo_google_geral":             "Embedding · Google Geral",
    "emb_representativo_ontologia":                "Embedding · Ontologia",
}


@st.cache_resource
def get_connection():
    return sqlite3.connect(str(DB_PATH), check_same_thread=False)


@st.cache_data(ttl=60)
def get_abordagens():
    con = get_connection()
    rows = con.execute("SELECT DISTINCT abordagem FROM pages ORDER BY abordagem").fetchall()
    return [r[0] for r in rows]


@st.cache_data(ttl=60)
def get_stats():
    con = get_connection()
    total   = con.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
    accepts = con.execute("SELECT COUNT(*) FROM pages WHERE decision_url='ACCEPT'").fetchone()[0]
    urls    = con.execute("SELECT COUNT(DISTINCT url) FROM pages").fetchone()[0]
    return total, accepts, urls


def label(abordagem: str) -> str:
    return ABORDAGEM_LABELS.get(abordagem, abordagem)


# ── Cabeçalho ─────────────────────────────────────────────────────────────────
st.title("🔍 Repositório do Focused Crawler — TEA")
st.caption("Dissertação PGCC/UEFS · José Aloísio Góes · experimento_03")

total, accepts, urls_unicas = get_stats()
c1, c2, c3 = st.columns(3)
c1.metric("Páginas indexadas", f"{total:,}")
c2.metric("Aceitas (decision_url)", f"{accepts:,}")
c3.metric("URLs únicas", f"{urls_unicas:,}")

st.divider()

# ── Abas principais ────────────────────────────────────────────────────────────
tab_busca, tab_comparar, tab_entidades, tab_abordagem = st.tabs([
    "🔎 Busca por palavra-chave",
    "⚖️ Comparar abordagens por URL",
    "🏷️ Entidades extraídas",
    "📊 Páginas por abordagem",
])

# ════════════════════════════════════════════════════════════════════════════════
# ABA 1 — Busca por palavra-chave
# ════════════════════════════════════════════════════════════════════════════════
with tab_busca:
    st.subheader("Busca por palavra-chave no título, excerpt ou texto")

    col_q, col_dec, col_ab = st.columns([3, 1, 2])
    with col_q:
        query = st.text_input("Palavra-chave", placeholder="ex: diagnóstico, intervenção, dsm")
    with col_dec:
        dec_filter = st.selectbox("Decisão", ["Todas", "ACCEPT", "REJECT"])
    with col_ab:
        abordagens = get_abordagens()
        ab_options = ["Todas"] + [label(a) for a in abordagens]
        ab_filter  = st.selectbox("Abordagem", ab_options)

    if query:
        con = get_connection()
        like = f"%{query}%"
        params: list = [like, like, like]

        sql = """
            SELECT abordagem, url, title, excerpt, score_url, decision_url, crawl_depth
            FROM pages
            WHERE (title LIKE ? OR excerpt LIKE ? OR main_text LIKE ?)
        """
        if dec_filter != "Todas":
            sql += " AND decision_url = ?"
            params.append(dec_filter)

        if ab_filter != "Todas":
            ab_key = next((k for k, v in ABORDAGEM_LABELS.items() if v == ab_filter), None)
            if ab_key:
                sql += " AND abordagem = ?"
                params.append(ab_key)

        sql += " ORDER BY decision_url, score_url DESC LIMIT 200"
        rows = con.execute(sql, params).fetchall()

        st.write(f"**{len(rows)} resultado(s)** para `{query}`")

        for r in rows:
            ab, url, title, excerpt, score, dec, depth = r
            color = "🟢" if dec == "ACCEPT" else "🔴"
            with st.expander(f"{color} {title or url[:80]}  —  {label(ab)}"):
                st.markdown(f"**URL:** [{url}]({url})")
                st.markdown(f"**Abordagem:** `{label(ab)}`  |  "
                            f"**Decisão:** `{dec}`  |  "
                            f"**Score URL:** `{score}`  |  "
                            f"**Profundidade:** `{depth}`")
                if excerpt:
                    st.markdown(f"**Resumo:** {excerpt}")

                # Frases-chave e entidades
                ks = con.execute(
                    "SELECT sentence FROM key_sentences WHERE url=? AND abordagem=? LIMIT 5",
                    (url, ab)
                ).fetchall()
                if ks:
                    st.markdown("**Frases-chave:**")
                    for s in ks:
                        st.markdown(f"- {s[0]}")

    else:
        st.info("Digite uma palavra-chave para pesquisar no conteúdo coletado.")

# ════════════════════════════════════════════════════════════════════════════════
# ABA 2 — Comparar abordagens por URL
# ════════════════════════════════════════════════════════════════════════════════
with tab_comparar:
    st.subheader("Como cada abordagem classificou a mesma URL?")

    url_input = st.text_input("Cole uma URL", placeholder="https://...")

    if url_input:
        con = get_connection()
        rows = con.execute(
            "SELECT abordagem, decision_url, score_url, decision_page, score_page, title, excerpt "
            "FROM pages WHERE url = ? ORDER BY abordagem",
            (url_input.strip(),)
        ).fetchall()

        if not rows:
            st.warning("URL não encontrada no repositório consolidado.")
        else:
            title_ex = rows[0][5] or ""
            st.markdown(f"**{title_ex}**")
            st.markdown(f"[{url_input}]({url_input})")
            excerpt_ex = rows[0][6] or ""
            if excerpt_ex:
                st.caption(excerpt_ex[:300])

            st.divider()

            cols = st.columns(min(len(rows), 4))
            for i, r in enumerate(rows):
                ab, dec_url, sc_url, dec_page, sc_page, *_ = r
                col = cols[i % len(cols)]
                icon = "✅" if dec_url == "ACCEPT" else "❌"
                col.metric(label(ab), f"{icon} {dec_url}", f"score={sc_url}")

            ents = con.execute(
                "SELECT DISTINCT entity FROM entities WHERE url=? ORDER BY entity",
                (url_input.strip(),)
            ).fetchall()
            if ents:
                st.markdown(f"**Entidades extraídas ({len(ents)}):**")
                st.write(", ".join(e[0] for e in ents))
    else:
        st.info("Cole uma URL para ver como cada abordagem a classificou.")

# ════════════════════════════════════════════════════════════════════════════════
# ABA 3 — Entidades extraídas
# ════════════════════════════════════════════════════════════════════════════════
with tab_entidades:
    st.subheader("Entidades mais frequentes por abordagem")

    ab_ent = st.selectbox(
        "Abordagem",
        ["(todas)"] + [label(a) for a in get_abordagens()],
        key="ab_ent"
    )
    top_n = st.slider("Top N entidades", 10, 100, 30)

    con = get_connection()
    if ab_ent == "(todas)":
        rows = con.execute(
            f"SELECT entity, COUNT(*) as n FROM entities "
            f"GROUP BY entity ORDER BY n DESC LIMIT {top_n}"
        ).fetchall()
    else:
        ab_key = next((k for k, v in ABORDAGEM_LABELS.items() if v == ab_ent), ab_ent)
        rows = con.execute(
            f"SELECT entity, COUNT(*) as n FROM entities WHERE abordagem=? "
            f"GROUP BY entity ORDER BY n DESC LIMIT {top_n}",
            (ab_key,)
        ).fetchall()

    if rows:
        import pandas as pd
        df = pd.DataFrame(rows, columns=["Entidade", "Frequência"])
        col_t, col_c = st.columns([1, 2])
        with col_t:
            st.dataframe(df, use_container_width=True, hide_index=True)
        with col_c:
            st.bar_chart(df.set_index("Entidade")["Frequência"])
    else:
        st.info("Nenhuma entidade encontrada para os filtros selecionados.")

# ════════════════════════════════════════════════════════════════════════════════
# ABA 4 — Páginas por abordagem
# ════════════════════════════════════════════════════════════════════════════════
with tab_abordagem:
    st.subheader("Páginas aceitas por abordagem")

    ab_sel = st.selectbox(
        "Selecione a abordagem",
        [label(a) for a in get_abordagens()],
        key="ab_sel"
    )
    dec_sel = st.radio("Decisão", ["ACCEPT", "REJECT", "Todas"], horizontal=True)

    ab_key = next((k for k, v in ABORDAGEM_LABELS.items() if v == ab_sel), ab_sel)
    con = get_connection()

    sql = "SELECT url, title, score_url, decision_url, crawl_depth, source_type FROM pages WHERE abordagem=?"
    params2: list = [ab_key]
    if dec_sel != "Todas":
        sql += " AND decision_url=?"
        params2.append(dec_sel)
    sql += " ORDER BY decision_url, score_url DESC"

    rows = con.execute(sql, params2).fetchall()
    st.write(f"**{len(rows)} página(s)**")

    if rows:
        import pandas as pd
        df = pd.DataFrame(rows, columns=["URL", "Título", "Score URL", "Decisão", "Profundidade", "Tipo"])
        df["URL"] = df["URL"].apply(lambda u: f'<a href="{u}" target="_blank">{u[:70]}...</a>' if len(u) > 70 else f'<a href="{u}" target="_blank">{u}</a>')
        st.write(df.to_html(escape=False, index=False), unsafe_allow_html=True)
