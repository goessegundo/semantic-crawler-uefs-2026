#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Consolida anotações de múltiplos avaliadores e gera o conjunto de referência
(gold standard) para avaliação do focused crawler TEA.

Protocolo de anotação (tri-estado ACCEPT / REJECT / PENDENTE, todos EXPLÍCITOS):
  - Avaliador 1 (Especialista) e Avaliador 2 (Pesquisador) anotam as URLs
    processáveis do pool (ver build_pool_enriched.py / build_annotation_workbooks.py).
  - Todo item deve receber uma marcação EXPLÍCITA do avaliador: ACCEPT, REJECT
    ou PENDENTE. PENDENTE é um RÓTULO HUMANO válido (o avaliador julgou e não
    conseguiu decidir, ou a página não pôde ser observada) — mas precisa ser
    escolhido ativamente. Distinto do estado interno "PENDING" usado abaixo
    para divergência ainda sem árbitro. Ver seção "Terminologia".
  - CÉLULA EM BRANCO NÃO é tratada como PENDENTE — é tratada como MISSING
    (item não preenchido / anotação incompleta), reportada separadamente na
    consolidação para devolução ao avaliador, e mantida FORA do gold até ser
    completada.
  - URLs em que Av1 e Av2 concordam (inclusive quando ambos marcam PENDENTE
    explicitamente) → rótulo final direto.
  - URLs divergentes → enviadas ao Avaliador 3 (árbitro).
  - O rótulo do Avaliador 3 é a decisão final nos casos divergentes.
  - URLs tecnicamente pendentes (--pool, coluna status_tecnico=pendente_tecnico
    no pool enriquecido) recebem gold_final=PENDENTE automaticamente,
    independentemente de rótulo humano, preservando o motivo técnico bruto —
    nenhuma abordagem produziu conteúdo observável para essas URLs. Essas
    URLs nem chegam a ser oferecidas aos avaliadores (só as processáveis
    entram nas planilhas de anotação).

Terminologia (não confundir três conceitos distintos):
  - "PENDENTE" (rótulo humano EXPLÍCITO, coluna label_av*) → avaliador julgou
    ativamente e marcou PENDENTE (dúvida genuína, ou página não observável),
    ou o item é tecnicamente pendente (--pool).
  - "MISSING"  (valor interno de `agreement`/`final_label`) → célula de label
    ficou em branco; avaliador não expressou nenhuma decisão. NÃO é uma
    decisão do avaliador — é uma pendência de PREENCHIMENTO, reportada para
    devolução.
  - "PENDING"  (valor interno de `agreement`/`final_label`) → divergência
    entre Av1 e Av2 (ambos com rótulo explícito) que AINDA aguarda o
    Avaliador 3.

Métricas geradas:
  - Concordância bruta (%)
  - Cohen's Kappa (κ) entre Avaliador 1 e Avaliador 2 (apenas sobre pares
    decisivos ACCEPT/REJECT, com ambos os rótulos explícitos — PENDENTE e
    MISSING são tratados como abstenção, fora do cálculo de kappa)
  - Interpretação do κ segundo Landis & Koch (1977)

Formato de entrada esperado para cada avaliador:
  CSV com colunas: url, label
  Onde label ∈ {ACCEPT, REJECT, PENDENTE, VERDADEIRO, FALSO, 1, 0, SIM, NAO}
  Célula vazia (ou valor não reconhecido) é tratada como MISSING — anotação
  incompleta, NUNCA como PENDENTE. Ver relatório de itens incompletos ao
  rodar 'consolidate'.

Saída:
  relevance_judgments.csv com colunas:
    url, status_tecnico, label_av1, label_av2, label_av3, final_label, agreement

Uso:
  python build_gold.py \\
      --av1 anotacao_especialista.xlsx_convertida.csv \\
      --av2 anotacao_pesquisador_convertida.csv \\
      --output out_eval/relevance_judgments.csv

  Incluindo os itens tecnicamente pendentes do pool (gold_final=PENDENTE
  automático para eles, sem depender de rótulo humano):
  python build_gold.py \\
      --av1 anotacoes_especialista.csv \\
      --av2 anotacoes_pesquisador.csv \\
      --pool out_eval/pool_gold04/pool_enriched.csv \\
      --output out_eval/relevance_judgments.csv

  Com árbitro (obrigatório quando há divergências):
  python build_gold.py \\
      --av1 anotacoes_especialista.csv \\
      --av2 anotacoes_pesquisador.csv \\
      --av3 anotacoes_arbitro.csv \\
      --output out_eval/relevance_judgments.csv

  Gera template de anotação para novas URLs:
  python build_gold.py template \\
      --urls novas_urls.txt \\
      --output anotacoes_av1.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ── Normalização ────────────────────────────────────────────────────────────

def normalize(label: Optional[str]) -> Optional[str]:
    """
    Normaliza o rótulo bruto de um avaliador para ACCEPT / REJECT / PENDENTE,
    ou None quando não há marcação explícita.

    None é retornado para: label ausente (None), célula vazia/em branco, ou
    qualquer um dos tokens que representam "sem resposta" (N/A, -, etc.).
    None significa MISSING (anotação incompleta) em `consolidate()` — NUNCA é
    tratado como PENDENTE. PENDENTE só é retornado quando o avaliador marcou
    ativamente essa opção ("PENDENTE"/"PENDING" no texto da célula) — é um
    rótulo humano explícito, distinto do estado interno "PENDING" usado em
    `consolidate()` para divergência sem árbitro (ver docstring do módulo).
    """
    if label is None:
        return None
    v = str(label).strip().upper()
    if v in ("", "N/A", "NA", "NONE", "NULL", "-"):
        return None
    if v in ("PENDENTE", "PENDING"):
        return "PENDENTE"
    if v in ("ACCEPT", "VERDADEIRO", "TRUE", "SIM", "YES", "RELEVANTE", "1"):
        return "ACCEPT"
    if v in ("REJECT", "FALSO", "FALSE", "NAO", "NÃO", "IRRELEVANTE", "0"):
        return "REJECT"
    # Valor não reconhecido: não presumir PENDENTE nem nenhuma decisão —
    # trata como MISSING (mesma semântica de célula vazia) para forçar
    # revisão/correção manual em vez de mascarar um valor inesperado.
    return None


# ── Leitura de arquivo de anotações ─────────────────────────────────────────

def load_annotations(path: str) -> Dict[str, Optional[str]]:
    """Lê CSV (url, label) e retorna dict normalizado."""
    data: Dict[str, Optional[str]] = {}
    print(f"[GOLD] Lendo: {path}")
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        url_col = next((c for c in fields if "url" in c.lower()), None)
        lbl_col = next(
            (c for c in fields
             if any(k in c.lower() for k in ("label", "relev", "decisao", "decisão", "class"))),
            None,
        )
        if not url_col:
            raise SystemExit(f"[ERRO] Coluna 'url' não encontrada em {path}. Colunas: {fields}")
        if not lbl_col:
            # fallback: segunda coluna
            lbl_col = fields[1] if len(fields) > 1 else None
        if not lbl_col:
            raise SystemExit(f"[ERRO] Coluna de rótulo não encontrada em {path}. Colunas: {fields}")

        for row in reader:
            url = (row.get(url_col) or "").strip()
            if not url:
                continue
            # Linha presente na planilha do avaliador com célula de label
            # vazia (ou valor não reconhecido) -> None = MISSING (anotação
            # incompleta), nunca PENDENTE — ver normalize().
            data[url] = normalize(row.get(lbl_col))

    n_missing = sum(1 for v in data.values() if v is None)
    print(f"[GOLD]   {len(data)} URLs lidas ({n_missing} sem marcação explícita — MISSING).")
    return data


def load_pool_status(path: str) -> Dict[str, str]:
    """Lê pool_enriched.csv e retorna {url: status_tecnico}."""
    status: Dict[str, str] = {}
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            url = (row.get("url") or "").strip()
            if url:
                status[url] = (row.get("status_tecnico") or "").strip()
    return status


# ── Cohen's Kappa ────────────────────────────────────────────────────────────

def cohen_kappa(labels_a: list[Optional[str]],
                labels_b: list[Optional[str]]) -> float:
    """
    Calcula Cohen's Kappa entre duas listas de rótulos.
    Pares em que algum dos dois é None ou PENDENTE são excluídos (PENDENTE é
    tratado como abstenção — mesma convenção usada para valores ausentes).
    """
    pairs = [(a, b) for a, b in zip(labels_a, labels_b)
             if a is not None and b is not None and a != "PENDENTE" and b != "PENDENTE"]
    if not pairs:
        return float("nan")

    n = len(pairs)
    agree = sum(1 for a, b in pairs if a == b)
    p_o = agree / n  # concordância observada

    # Probabilidades marginais
    cats = {"ACCEPT", "REJECT"}
    p_a: Dict[str, float] = {}
    p_b: Dict[str, float] = {}
    for cat in cats:
        p_a[cat] = sum(1 for a, _ in pairs if a == cat) / n
        p_b[cat] = sum(1 for _, b in pairs if b == cat) / n

    p_e = sum(p_a.get(cat, 0) * p_b.get(cat, 0) for cat in cats)  # concordância esperada

    if p_e == 1.0:
        return 1.0
    return (p_o - p_e) / (1.0 - p_e)


def kappa_interpretation(kappa: float) -> str:
    """Escala de Landis & Koch (1977)."""
    if kappa != kappa:  # NaN
        return "N/D"
    if kappa < 0:
        return "Discordância"
    if kappa < 0.20:
        return "Insignificante"
    if kappa < 0.40:
        return "Fraca"
    if kappa < 0.60:
        return "Moderada"
    if kappa < 0.80:
        return "Substancial"
    return "Quase perfeita"


# ── Consolidação ─────────────────────────────────────────────────────────────

def consolidate(
    av1: Dict[str, Optional[str]],
    av2: Dict[str, Optional[str]],
    av3: Optional[Dict[str, Optional[str]]] = None,
    pool_status: Optional[Dict[str, str]] = None,
) -> tuple[list[dict], dict]:
    """
    Consolida as anotações seguindo o protocolo tri-estado EXPLÍCITO
    (ACCEPT/REJECT/PENDENTE — célula em branco NÃO é PENDENTE, é MISSING):
      - status_tecnico=pendente_tecnico (via --pool) -> gold_final=PENDENTE
        direto, SEM depender de rótulo humano (nenhuma abordagem produziu
        conteúdo observável; preserva o rótulo humano bruto, se houver, nas
        colunas label_av1/av2/av3 — só o final é forçado).
      - Anotação incompleta (Av1 e/ou Av2 com célula em branco / não
        reconhecida = None) → NÃO entra em concordância/divergência; fica
        marcada como MISSING e é reportada para devolução ao avaliador. Não
        recebe gold_final até ser completada com uma marcação explícita.
      - Concordância (Av1 == Av2 explícitos, inclusive PENDENTE == PENDENTE)
        → rótulo final direto.
      - Divergência (qualquer par explícito diferente, inclusive ACCEPT vs
        PENDENTE ou REJECT vs PENDENTE) → rótulo do Avaliador 3 (árbitro).
      - Divergência sem árbitro → agreement/final_label internos = 'PENDING'
        (estado de fluxo, não confundir com o rótulo humano "PENDENTE" nem
        com "MISSING").

    pool_status, se fornecido, é {url: status_tecnico} lido do pool
    enriquecido (build_pool_enriched.py) — usado apenas para a regra acima;
    também garante que URLs pendente_tecnico apareçam no gold mesmo se
    ausentes das planilhas dos avaliadores (não seriam anotadas por não
    terem conteúdo observável).

    Retorna (rows, stats).
    """
    pool_status = pool_status or {}
    all_urls = sorted(set(av1) | set(av2) | set(pool_status))
    rows: list[dict] = []
    stats: dict = {
        "total": 0,
        "agree": 0,
        "disagree": 0,
        "pending": 0,            # divergentes sem árbitro (estado interno PENDING)
        "resolved": 0,           # divergentes resolvidos pelo árbitro
        "missing": 0,            # anotação incompleta (célula em branco / não reconhecida)
        "missing_av1": 0,
        "missing_av2": 0,
        "pendente_tecnico": 0,   # gold_final forçado por status_tecnico
    }

    for url in all_urls:
        l1 = av1.get(url)
        l2 = av2.get(url)
        l3 = av3.get(url) if av3 else None
        status_tecnico = pool_status.get(url, "")

        stats["total"] += 1

        if status_tecnico == "pendente_tecnico":
            stats["pendente_tecnico"] += 1
            final = "PENDENTE"
            agreement = "PENDENTE_TECNICO"
        # Anotação incompleta: célula em branco (ou não reconhecida) em
        # pelo menos um dos dois avaliadores principais. NUNCA presumir
        # PENDENTE aqui — é uma pendência de PREENCHIMENTO, não uma decisão.
        elif l1 is None or l2 is None:
            stats["missing"] += 1
            if l1 is None:
                stats["missing_av1"] += 1
            if l2 is None:
                stats["missing_av2"] += 1
            final = None
            agreement = "MISSING"
        elif l1 == l2:
            stats["agree"] += 1
            final = l1
            agreement = "AGREE"
        else:
            stats["disagree"] += 1
            if l3 is not None:
                stats["resolved"] += 1
                final = l3
                agreement = "RESOLVED"
            else:
                stats["pending"] += 1
                final = None
                agreement = "PENDING"

        # final_label: None só ocorre em MISSING (sem preenchimento) ou
        # PENDING (divergência sem árbitro) — usa o próprio valor de
        # `agreement` como fallback textual em vez de assumir "PENDING" às
        # cegas (evitaria rotular incorretamente um item MISSING como se
        # fosse uma divergência aguardando árbitro).
        rows.append({
            "url":            url,
            "status_tecnico": status_tecnico,
            "label_av1":      l1 or "",
            "label_av2":      l2 or "",
            "label_av3":      l3 or "",
            "final_label":    final if final is not None else agreement,
            "agreement":      agreement,
        })

    return rows, stats


# ── Relatório ────────────────────────────────────────────────────────────────

def print_report(rows: list[dict], stats: dict) -> None:
    av1_labels = [r["label_av1"] or None for r in rows]
    av2_labels = [r["label_av2"] or None for r in rows]

    n = stats["total"]
    agree = stats["agree"]
    disagree = stats["disagree"]
    pct_agree = agree / (agree + disagree) * 100 if (agree + disagree) > 0 else 0.0

    kappa = cohen_kappa(av1_labels, av2_labels)
    interp = kappa_interpretation(kappa)

    missing = stats.get("missing", 0)

    print("\n" + "=" * 56)
    print("  CONSOLIDAÇÃO DO CONJUNTO DE REFERÊNCIA (GOLD)")
    print("=" * 56)
    print(f"  Total de URLs          : {n}")
    print(f"  Concordância (Av1=Av2) : {agree}  ({pct_agree:.1f}%)")
    print(f"  Divergência            : {disagree}")
    print(f"    Resolvidas (Av3)     : {stats['resolved']}")
    print(f"    Pendentes (sem Av3)  : {stats['pending']}")
    print(f"  Anotação INCOMPLETA (MISSING) : {missing}  "
          f"(Av1 sem marcação: {stats.get('missing_av1', 0)}  |  "
          f"Av2 sem marcação: {stats.get('missing_av2', 0)})")
    print(f"\n  Cohen's κ  (Av1 × Av2): {kappa:.4f}  [{interp}]  "
          f"(calculado só sobre pares ACCEPT/REJECT explícitos)")
    print("=" * 56)

    # Distribuição do rótulo final
    accept   = sum(1 for r in rows if r["final_label"] == "ACCEPT")
    reject   = sum(1 for r in rows if r["final_label"] == "REJECT")
    pendente = sum(1 for r in rows if r["final_label"] == "PENDENTE")
    pending  = sum(1 for r in rows if r["final_label"] == "PENDING")
    print(f"\n  Rótulos finais:")
    print(f"    ACCEPT   : {accept}")
    print(f"    REJECT   : {reject}")
    print(f"    PENDENTE : {pendente}  (rótulo humano EXPLÍCITO — avaliador julgou e marcou "
          f"PENDENTE ativamente, ou pendência técnica de {stats.get('pendente_tecnico', 0)} URLs)")
    print(f"    PENDING  : {pending}  ← divergência sem árbitro, precisam do Avaliador 3")
    print(f"    MISSING  : {missing}  ← NÃO entram no gold; devolver ao(s) avaliador(es) "
          f"para completar (célula em branco ou valor não reconhecido)")
    print()

    if missing > 0:
        print("  URLs com ANOTAÇÃO INCOMPLETA (devolver para preenchimento):")
        for r in rows:
            if r["agreement"] == "MISSING":
                falta = []
                if not r["label_av1"]:
                    falta.append("Av1")
                if not r["label_av2"]:
                    falta.append("Av2")
                print(f"    falta={'+'.join(falta):8s}  {r['url'][:90]}")
        print()

    if pending > 0:
        print("  URLs PENDENTES (divergência sem árbitro):")
        for r in rows:
            if r["final_label"] == "PENDING":
                print(f"    Av1={r['label_av1']}  Av2={r['label_av2']}  {r['url'][:80]}")
        print()


# ── Template de anotação ─────────────────────────────────────────────────────

def cmd_template(args: argparse.Namespace) -> None:
    urls_path = Path(args.urls)
    if not urls_path.exists():
        raise SystemExit(f"[ERRO] Arquivo não encontrado: {urls_path}")

    urls = [line.strip() for line in urls_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["url", "label"])
        writer.writeheader()
        for url in urls:
            writer.writerow({"url": url, "label": ""})

    print(f"[GOLD] Template gerado: {out}  ({len(urls)} URLs)")
    print("[GOLD] Preencha a coluna 'label' com ACCEPT ou REJECT para cada URL.")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="Consolida anotações de múltiplos avaliadores em um gold standard."
    )
    sub = p.add_subparsers(dest="command")

    # --- consolidate (default) ---
    pc = sub.add_parser(
        "consolidate",
        help="Consolida anotações e calcula concordância (default).",
    )
    pc.add_argument("--av1", required=True,
                    help="CSV de anotações do Avaliador 1 (especialista).")
    pc.add_argument("--av2", required=True,
                    help="CSV de anotações do Avaliador 2 (pesquisador).")
    pc.add_argument("--av3",
                    help="CSV de anotações do Avaliador 3 (árbitro, opcional).")
    pc.add_argument("--pool",
                    help="pool_enriched.csv (build_pool_enriched.py), opcional. Quando "
                         "informado, URLs com status_tecnico=pendente_tecnico recebem "
                         "gold_final=PENDENTE automaticamente, mesmo sem rótulo humano.")
    pc.add_argument("--output", default="out_eval/relevance_judgments.csv",
                    help="Caminho de saída do gold consolidado.")

    # --- template ---
    pt = sub.add_parser(
        "template",
        help="Gera CSV vazio para preenchimento manual.",
    )
    pt.add_argument("--urls", required=True,
                    help="Arquivo .txt com uma URL por linha.")
    pt.add_argument("--output", default="anotacoes_template.csv")

    # --- pending ---
    pp = sub.add_parser(
        "pending",
        help="Lista URLs pendentes (divergentes sem árbitro) de um gold existente.",
    )
    pp.add_argument("--gold", required=True,
                    help="CSV gold gerado pelo comando 'consolidate'.")
    pp.add_argument("--output", default="pending_av3.csv",
                    help="CSV de saída para o Avaliador 3 preencher.")

    args = p.parse_args()

    # Compatibilidade: sem subcomando → usa consolidate
    if args.command is None:
        # Tenta ler como se fosse 'consolidate' com args antigos
        p.print_help()
        return

    if args.command == "template":
        cmd_template(args)
        return

    if args.command == "pending":
        gold_path = Path(args.gold)
        if not gold_path.exists():
            raise SystemExit(f"[ERRO] Gold não encontrado: {gold_path}")
        with gold_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        pending = [r for r in rows if r.get("final_label") == "PENDING"]
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["url", "label_av1", "label_av2", "label"])
            writer.writeheader()
            for r in pending:
                writer.writerow({
                    "url": r["url"],
                    "label_av1": r["label_av1"],
                    "label_av2": r["label_av2"],
                    "label": "",
                })
        print(f"[GOLD] {len(pending)} URLs pendentes exportadas para: {out}")
        print("[GOLD] Preencha a coluna 'label' (Avaliador 3) e reexecute 'consolidate'.")
        return

    # consolidate
    av1 = load_annotations(args.av1)
    av2 = load_annotations(args.av2)
    av3 = load_annotations(args.av3) if args.av3 else None
    pool_status = load_pool_status(args.pool) if args.pool else None

    rows, stats = consolidate(av1, av2, av3, pool_status=pool_status)
    print_report(rows, stats)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["url", "status_tecnico", "label_av1", "label_av2", "label_av3",
                           "final_label", "agreement"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"[GOLD] Gold consolidado salvo em: {out}")
    print(f"[GOLD] Apenas URLs com final_label=ACCEPT/REJECT são usadas na avaliação.")
    print(f"[GOLD] URLs com final_label=PENDENTE (rótulo humano explícito ou pendência técnica), "
          f"PENDING (divergência sem árbitro) e MISSING (anotação incompleta) ficam fora das "
          f"métricas até serem resolvidas/completadas.\n")


if __name__ == "__main__":
    main()
