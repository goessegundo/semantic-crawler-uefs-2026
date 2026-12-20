"""Testa quantas das 166 URLs do gold do piloto ainda respondem hoje
(2026-08-29), antes de investir tempo em baixar e processar tudo.
NAO altera nenhum artefato historico."""
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, r"<PROJECT_ROOT>")
import requests

BASE = Path(r"<PROJECT_ROOT>")
GOLD = BASE / "pilot_gold.csv"
OUT = Path(r"<PROJECT_ROOT>\recalibracao_minilm_complementar_2026-08-29")

urls = []
with GOLD.open(encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        if r["final_label"].strip().upper() in ("ACCEPT", "REJECT"):
            urls.append(r["url"])

print(f"Total de URLs a testar: {len(urls)}")

results = []
ok = 0
fail = 0
headers = {"User-Agent": "Mozilla/5.0 (compatible; PesquisaAcademicaUEFS/1.0)"}
for i, url in enumerate(urls, 1):
    status = None
    err = None
    try:
        resp = requests.get(url, headers=headers, timeout=15, allow_redirects=True)
        status = resp.status_code
        ok_flag = 200 <= status < 400
    except Exception as e:
        ok_flag = False
        err = type(e).__name__
    if ok_flag:
        ok += 1
    else:
        fail += 1
    results.append((url, status, err, ok_flag))
    if i % 20 == 0:
        print(f"  ... {i}/{len(urls)} testadas (ok={ok}, fail={fail})")

print(f"\nRESULTADO: {ok}/{len(urls)} responderam com sucesso (2xx-3xx), {fail} falharam")

out_csv = OUT / "disponibilidade_piloto_2026-08-29.csv"
with out_csv.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["url", "status_code", "erro", "ok"])
    for url, status, err, ok_flag in results:
        w.writerow([url, status, err, int(ok_flag)])
print(f"Detalhes salvos em: {out_csv}")
