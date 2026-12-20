#!/usr/bin/env python
"""
Repositório temático de páginas TEA coletadas pelo focused crawler.

Comandos:
  import   — importa registros de um JSONL gerado com --extract
  search   — consulta o repositório com filtros combinados
  stats    — exibe estatísticas agregadas
  export   — exporta registros filtrados para JSONL ou CSV
  shell    — modo interativo de busca

Exemplos:
  python query_repo.py import --jsonl out/structured_XYZ.jsonl --db tea.db

  python query_repo.py search --db tea.db --entity "aba" --source-type academic
  python query_repo.py search --db tea.db --query "diagnóstico precoce" --top-k 5
  python query_repo.py search --db tea.db --decision-url ACCEPT --min-score 0.6

  python query_repo.py stats --db tea.db

  python query_repo.py export --db tea.db --out resultados.csv --format csv
  python query_repo.py export --db tea.db --out resultados.jsonl --entity autismo

  python query_repo.py shell --db tea.db
"""

from __future__ import annotations

import argparse
import json
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from focused_crawler.repository import Repository


# -----------------------------------------------------------------------
# Formatação de saída
# -----------------------------------------------------------------------

def _print_record(rec: dict, verbose: bool = False) -> None:
    title = rec.get("title") or rec.get("url") or "(sem título)"
    url = rec.get("url", "")
    lang = rec.get("language", "?")
    src = rec.get("source_type", "?")
    date = rec.get("date") or "s/d"
    sU = rec.get("score_url", 0.0)
    sP = rec.get("score_page", 0.0)
    dU = rec.get("decision_url", "N/A")
    dP = rec.get("decision_page", "N/A")
    ents = rec.get("ontology_entities", [])

    print(f"\n  {title[:80]}")
    print(f"  URL     : {url[:100]}")
    print(f"  Fonte   : {src} | Idioma: {lang} | Data: {date}")
    print(f"  Score   : URL={sU:.3f} ({dU})  Página={sP:.3f} ({dP})")
    if ents:
        print(f"  Entidades ({len(ents)}): {', '.join(ents[:10])}" +
              (" ..." if len(ents) > 10 else ""))
    if verbose:
        excerpt = rec.get("excerpt", "")
        if excerpt:
            print(f"  Trecho  : {excerpt[:200]}")
        sents = rec.get("key_sentences", [])
        for i, s in enumerate(sents[:3], 1):
            print(f"  Frase {i} : {s[:120]}")
    print("  " + "-" * 78)


def _print_stats(st: dict) -> None:
    print(f"\n  Total de páginas: {st['total_pages']}")
    print(f"  Score URL médio : {st['avg_score_url']:.4f}")
    print(f"  Score página médio: {st['avg_score_page']:.4f}")

    print("\n  Por tipo de fonte:")
    for k, v in st["by_source_type"].items():
        print(f"    {k:<15} {v:>5}")

    print("\n  Por idioma:")
    for k, v in st["by_language"].items():
        print(f"    {k:<6} {v:>5}")

    print("\n  Por decisão de URL:")
    for k, v in st["by_decision_url"].items():
        print(f"    {k:<10} {v:>5}")

    print("\n  Top 20 entidades TEA:")
    for ent, cnt in st["top_entities"]:
        bar = "█" * min(cnt, 40)
        print(f"    {ent:<40} {cnt:>4}  {bar}")
    print()


# -----------------------------------------------------------------------
# Subcomandos
# -----------------------------------------------------------------------

def cmd_import(args: argparse.Namespace) -> None:
    with Repository(args.db) as repo:
        for jsonl in args.jsonl:
            repo.import_jsonl(jsonl, verbose=True)


def cmd_search(args: argparse.Namespace) -> None:
    with Repository(args.db) as repo:
        results = repo.search(
            query=args.query,
            entity=args.entity,
            source_type=args.source_type,
            language=args.language,
            decision_url=args.decision_url,
            decision_page=args.decision_page,
            date_from=args.date_from,
            date_to=args.date_to,
            min_score_url=args.min_score,
            min_score_page=args.min_score_page,
            top_k=args.top_k,
        )

    if not results:
        print("  Nenhum resultado.")
        return

    print(f"\n  {len(results)} resultado(s):\n  {'=' * 78}")
    for rec in results:
        _print_record(rec, verbose=args.verbose)


def cmd_stats(args: argparse.Namespace) -> None:
    with Repository(args.db) as repo:
        st = repo.stats()
    _print_stats(st)


def cmd_export(args: argparse.Namespace) -> None:
    filters = {
        k: v for k, v in {
            "query": args.query,
            "entity": args.entity,
            "source_type": args.source_type,
            "language": args.language,
            "decision_url": args.decision_url,
            "min_score_url": args.min_score,
        }.items() if v is not None
    }

    with Repository(args.db) as repo:
        if args.format == "csv":
            n = repo.export_csv(args.out, **filters)
        else:
            n = repo.export_jsonl(args.out, **filters)

    print(f"[REPO] {n} registros exportados para {args.out}")


def cmd_shell(args: argparse.Namespace) -> None:
    print(f"\nRepositório: {args.db}")
    print("Modo interativo. Digite 'sair' para encerrar.")
    print("Filtros disponíveis: entity=<ent>  source=<tipo>  lang=<pt|en>")
    print("  decision=<ACCEPT|REJECT>  score=<float>  verbose")
    print("Exemplo: autismo source=academic verbose\n")

    with Repository(args.db) as repo:
        st = repo.stats()
        print(f"  {st['total_pages']} páginas no repositório.\n")

        while True:
            try:
                raw = input("Busca> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not raw or raw.lower() in ("sair", "exit", "quit"):
                break

            # Parse inline de filtros keyword=value
            tokens = raw.split()
            query_parts = []
            kwargs: dict = {}
            verbose = False

            for tok in tokens:
                if tok.lower() == "verbose":
                    verbose = True
                elif tok.startswith("entity="):
                    kwargs["entity"] = tok.split("=", 1)[1]
                elif tok.startswith("source="):
                    kwargs["source_type"] = tok.split("=", 1)[1]
                elif tok.startswith("lang="):
                    kwargs["language"] = tok.split("=", 1)[1]
                elif tok.startswith("decision="):
                    kwargs["decision_url"] = tok.split("=", 1)[1].upper()
                elif tok.startswith("score="):
                    try:
                        kwargs["min_score_url"] = float(tok.split("=", 1)[1])
                    except ValueError:
                        pass
                elif tok.startswith("top="):
                    try:
                        kwargs["top_k"] = int(tok.split("=", 1)[1])
                    except ValueError:
                        pass
                else:
                    query_parts.append(tok)

            q = " ".join(query_parts) or None
            results = repo.search(query=q, top_k=kwargs.pop("top_k", 10), **kwargs)

            if not results:
                print("  Nenhum resultado.\n")
                continue

            print(f"\n  {len(results)} resultado(s):")
            for rec in results:
                _print_record(rec, verbose=verbose)


# -----------------------------------------------------------------------
# Parser
# -----------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        description="Repositório temático de páginas TEA do focused crawler."
    )
    p.add_argument("--db", default="tea_repository.db",
                   help="Caminho do banco SQLite (default: tea_repository.db).")
    sub = p.add_subparsers(dest="command")

    # import
    pi = sub.add_parser("import", help="Importa registros de arquivo(s) JSONL.")
    pi.add_argument("--jsonl", nargs="+", required=True,
                    help="Um ou mais arquivos structured_*.jsonl.")

    # search
    ps = sub.add_parser("search", help="Busca páginas com filtros combinados.")
    ps.add_argument("--query", help="Texto livre (busca em título/excerto).")
    ps.add_argument("--entity", help="Entidade TEA exata (ex.: 'aba').")
    ps.add_argument("--source-type",
                    choices=["academic", "government", "ngo", "news", "general"])
    ps.add_argument("--language", choices=["pt", "en"])
    ps.add_argument("--decision-url", choices=["ACCEPT", "REJECT", "N/A"])
    ps.add_argument("--decision-page", choices=["ACCEPT", "REJECT", "N/A"])
    ps.add_argument("--date-from", help="Data mínima YYYY-MM-DD.")
    ps.add_argument("--date-to", help="Data máxima YYYY-MM-DD.")
    ps.add_argument("--min-score", type=float, help="Score URL mínimo.")
    ps.add_argument("--min-score-page", type=float, help="Score de página mínimo.")
    ps.add_argument("--top-k", type=int, default=20)
    ps.add_argument("--verbose", action="store_true",
                    help="Mostra excerto e sentenças-chave.")

    # stats
    sub.add_parser("stats", help="Exibe estatísticas agregadas do repositório.")

    # export
    pe = sub.add_parser("export", help="Exporta registros filtrados.")
    pe.add_argument("--out", required=True, help="Arquivo de saída.")
    pe.add_argument("--format", choices=["jsonl", "csv"], default="jsonl")
    pe.add_argument("--query")
    pe.add_argument("--entity")
    pe.add_argument("--source-type")
    pe.add_argument("--language")
    pe.add_argument("--decision-url")
    pe.add_argument("--min-score", type=float)

    # shell
    sub.add_parser("shell", help="Modo interativo de busca.")

    args = p.parse_args()

    if args.command == "import":
        cmd_import(args)
    elif args.command == "search":
        cmd_search(args)
    elif args.command == "stats":
        cmd_stats(args)
    elif args.command == "export":
        cmd_export(args)
    elif args.command == "shell":
        cmd_shell(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
