"""Validacao de integridade da reexecucao controlada de pre-download sobre o
pool de 408 URLs. Somente leitura -- nao recalcula nem altera nada."""
import csv
import json
from pathlib import Path

OUT_DIR = Path(r"<PROJECT_ROOT>\experimento_04_pool_url")
POOL_CSV = Path(r"<PROJECT_ROOT>\out_eval\pool_gold04\pool_enriched.csv")

with POOL_CSV.open(encoding="utf-8") as f:
    pool_urls = set(r["url"].strip() for r in csv.DictReader(f))
assert len(pool_urls) == 408

manifest = json.loads((OUT_DIR / "manifest.json").read_text(encoding="utf-8"))
approaches = manifest["approaches"]
print(f"Abordagens no manifest: {len(approaches)}")
assert len(approaches) == 13

problems = []
total_rows = 0
grand_counts = {"ACCEPT": 0, "REJECT": 0, "PENDENTE": 0}
per_approach_summary = []

for aid in approaches:
    p = OUT_DIR / aid / "decisions_pool_url.csv"
    with p.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    urls_here = [r["url"] for r in rows]
    n = len(rows)
    n_unique = len(set(urls_here))
    same_set = set(urls_here) == pool_urls
    decisions = set(r["decision"] for r in rows)
    valid_decisions = decisions <= {"ACCEPT", "REJECT", "PENDENTE"}
    counts = {k: sum(1 for r in rows if r["decision"] == k) for k in ("ACCEPT", "REJECT", "PENDENTE")}
    total_rows += n
    for k in counts:
        grand_counts[k] += counts[k]

    ok = (n == 408 and n_unique == 408 and same_set and valid_decisions)
    status = "OK" if ok else "PROBLEMA"
    if not ok:
        problems.append(dict(approach=aid, n=n, n_unique=n_unique, same_set=same_set,
                              valid_decisions=valid_decisions, decisions_found=list(decisions)))

    per_approach_summary.append((aid, n, counts, status))
    print(f"{status:9s} {aid:55s} n={n:4d} unicos={n_unique:4d} "
          f"mesmo_conjunto={same_set} decisoes_validas={valid_decisions} "
          f"ACCEPT={counts['ACCEPT']:3d} REJECT={counts['REJECT']:3d} PENDENTE={counts['PENDENTE']:3d}")

print()
print(f"Total de decisoes: {total_rows} (esperado 408*13={408*13})")
print(f"Totais globais: {grand_counts}")

if problems:
    print("\n### PROBLEMAS ENCONTRADOS ###")
    for pr in problems:
        print(pr)
else:
    print("\nNenhum problema encontrado: 13 pipelines, 408 URLs identicas em todas, "
          "decisoes apenas ACCEPT/REJECT/PENDENTE, sem duplicatas.")
