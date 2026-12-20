import csv
import glob
import statistics

OLD = glob.glob("experimento_04_dominio_old/onto/decisions_*.csv")[0]
NEW = glob.glob("experimento_04_dominio_ptbr_v2/onto/decisions_*.csv")[0]

def load(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {r["url"]: r for r in rows}

old = load(OLD)
new = load(NEW)

urls_old = set(old)
urls_new = set(new)
print("URLs old:", len(urls_old), "URLs new:", len(urls_new), "common:", len(urls_old & urls_new))
print("only old:", urls_old - urls_new)
print("only new:", urls_new - urls_old)

common = urls_old & urls_new
agree = 0
disagree = []
score_diffs = []
for u in common:
    do, dn = old[u]["decision"], new[u]["decision"]
    so, sn = float(old[u]["score"] or 0), float(new[u]["score"] or 0)
    score_diffs.append(sn - so)
    if do == dn:
        agree += 1
    else:
        disagree.append((u, do, so, dn, sn))

print(f"\nConcordância de decisão: {agree}/{len(common)} ({100*agree/len(common):.1f}%)")
print(f"Discordâncias: {len(disagree)}")
for u, do, so, dn, sn in disagree:
    print(f"  {u}\n    old: {do} ({so:.4f})  ->  new: {dn} ({sn:.4f})")

print(f"\nDiferença média de score (new - old): {statistics.mean(score_diffs):.5f}")
print(f"Desvio padrão da diferença: {statistics.pstdev(score_diffs):.5f}")
print(f"Diferença máx: {max(score_diffs):.4f}  Diferença mín: {min(score_diffs):.4f}")

# accept counts
acc_old = sum(1 for r in old.values() if r["decision"] == "ACCEPT")
acc_new = sum(1 for r in new.values() if r["decision"] == "ACCEPT")
print(f"\nACCEPT old: {acc_old}/{len(old)} ({100*acc_old/len(old):.1f}%)")
print(f"ACCEPT new: {acc_new}/{len(new)} ({100*acc_new/len(new):.1f}%)")
