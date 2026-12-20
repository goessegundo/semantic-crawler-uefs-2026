#!/usr/bin/env python
"""
Constrói um índice invertido TF-IDF sobre páginas coletadas pelo crawler
e permite consultas por linha de comando ou modo interativo.

Exemplos de uso:
  # Construir índice a partir de uma execução do crawler
  python query_index.py build \
      --decisions out_llm/decisions_XXX.csv \
      --pages-dir out_llm/pages_XXX \
      --decision-col decision_llm \
      --output index.json

  # Consultar índice existente
  python query_index.py search \
      --index index.json \
      --query "diagnóstico autismo criança"

  # Modo interativo
  python query_index.py search --index index.json --interactive
"""

import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from focused_crawler.retrieval import InvertedIndex, Indexer


def cmd_build(args: argparse.Namespace) -> None:
    indexer = Indexer()

    if args.decisions:
        idx = indexer.build_from_run(
            decisions_csv=args.decisions,
            pages_dir=args.pages_dir or "",
            decision_col=args.decision_col,
            accepted_only=not args.all,
        )
    elif args.pages_dir:
        idx = indexer.build_from_pages_dir(args.pages_dir)
    else:
        print("[ERRO] Informe --decisions ou --pages-dir.")
        sys.exit(1)

    st = idx.stats()
    if st["n_docs"] == 0:
        print("[AVISO] Nenhum documento indexado. Verifique os caminhos e a coluna de decisão.")
        sys.exit(1)

    out = Path(args.output)
    idx.save(out)
    print(f"[IDX] Índice salvo em: {out}")
    print(f"      Documentos : {st['n_docs']}")
    print(f"      Termos únicos: {st['n_terms']}")


def _print_results(results: list, query: str) -> None:
    if not results:
        print(f"  Nenhum resultado para: '{query}'")
        return

    print(f"\n  {'#':<4} {'Score':>8}  Título / URL")
    print("  " + "-" * 80)
    for rank, (doc_id, score, meta) in enumerate(results, 1):
        title = meta.get("title") or meta.get("url") or doc_id
        url = meta.get("url") or doc_id
        excerpt = meta.get("excerpt", "")[:120]
        print(f"  {rank:<4} {score:>8.4f}  {title[:70]}")
        print(f"           URL: {url}")
        if excerpt:
            print(f"           {excerpt}")
        print()


def cmd_search(args: argparse.Namespace) -> None:
    idx_path = Path(args.index)
    if not idx_path.exists():
        print(f"[ERRO] Índice não encontrado: {idx_path}")
        sys.exit(1)

    print(f"[IDX] Carregando índice de {idx_path} ...")
    idx = InvertedIndex.load(idx_path)
    st = idx.stats()
    print(f"[IDX] {st['n_docs']} documentos, {st['n_terms']} termos.")

    if args.interactive:
        print("\nModo interativo. Digite 'sair' para encerrar.\n")
        while True:
            try:
                query = input("Consulta> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not query or query.lower() in ("sair", "exit", "quit"):
                break
            results = idx.search(query, top_k=args.top_k, require_all=args.and_mode)
            _print_results(results, query)
    else:
        if not args.query:
            print("[ERRO] Informe --query ou use --interactive.")
            sys.exit(1)
        results = idx.search(args.query, top_k=args.top_k, require_all=args.and_mode)
        _print_results(results, args.query)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Índice invertido TF-IDF sobre páginas coletadas pelo focused crawler."
    )
    sub = parser.add_subparsers(dest="command")

    # --- build ---
    p_build = sub.add_parser("build", help="Constrói o índice a partir de uma execução do crawler.")
    p_build.add_argument("--decisions", help="CSV de decisões gerado pelo runner.")
    p_build.add_argument("--pages-dir", help="Diretório com HTMLs salvos (--save-pages).")
    p_build.add_argument("--decision-col", default="decision_llm",
                         help="Coluna de decisão a filtrar (ex.: decision_llm, decision_emb, decision_onto).")
    p_build.add_argument("--all", action="store_true",
                         help="Indexa todos os documentos, não só os ACCEPT.")
    p_build.add_argument("--output", default="index.json", help="Caminho do índice de saída.")

    # --- search ---
    p_search = sub.add_parser("search", help="Consulta um índice existente.")
    p_search.add_argument("--index", required=True, help="Caminho do arquivo de índice JSON.")
    p_search.add_argument("--query", help="Consulta em texto livre.")
    p_search.add_argument("--top-k", type=int, default=10, help="Número de resultados (default: 10).")
    p_search.add_argument("--and-mode", action="store_true",
                          help="Exige todos os termos da consulta (AND). Padrão: OR.")
    p_search.add_argument("--interactive", action="store_true",
                          help="Modo interativo para múltiplas consultas.")

    args = parser.parse_args()

    if args.command == "build":
        cmd_build(args)
    elif args.command == "search":
        cmd_search(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
