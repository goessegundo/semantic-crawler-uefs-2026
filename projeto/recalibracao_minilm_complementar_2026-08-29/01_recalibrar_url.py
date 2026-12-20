"""
Recalibracao complementar do MiniLM (estagio URL / pre-download), 2026-08-29.

NAO altera nenhum artefato historico. Le somente:
  - experimento_pilot/emb_representativo_google_scholar/inputs/seeds.txt
  - experimento_pilot/emb_representativo_google_scholar/discoveries_1783788383541.jsonl
    (execucao final do piloto, 2026-07-11, mesma que gerou o limiar 0.54/0.18 congelado)
  - pilot_gold.csv (rotulos humanos do piloto, ACCEPT/REJECT, 166 URLs validas)
  - representativo_google_geral.txt / representativo_google_scholar.txt / representativo_ontologia.txt

Reconstroi o LinkContext exatamente como focused_crawler/discovery.py
(ProvenanceStore), reutilizando o codigo real do projeto (import, sem copiar
ou modificar), e recalcula o score de EmbeddingScorer.score(url, anchor_text,
context_text) para as 3 variantes de texto representativo, com
max_seq_length=128 (fiel ao default original -- a questao de 512 tokens e
tratada separadamente, se decidido).

Saida: tudo dentro desta pasta nova (recalibracao_minilm_complementar_2026-08-29).
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, r"<PROJECT_ROOT>")

from focused_crawler.discovery import ProvenanceStore, LinkRecord, canonicalize
from focused_crawler.scoring.embedding import EmbeddingScorer

BASE = Path(r"<PROJECT_ROOT>")
OUT = Path(r"<PROJECT_ROOT>\recalibracao_minilm_complementar_2026-08-29")
PILOT_DIR = BASE / "experimento_pilot" / "emb_representativo_google_scholar"
DISCOVERIES = PILOT_DIR / "discoveries_1783788383541.jsonl"
SEEDS = PILOT_DIR / "inputs" / "seeds.txt"
GOLD = BASE / "pilot_gold.csv"
DOMAIN = "Transtorno do Espectro Autista (TEA)"

REP_TEXTS = {
    "google_scholar": BASE / "representativo_google_scholar.txt",
    "google_geral": BASE / "representativo_google_geral.txt",
    "ontologia": BASE / "representativo_ontologia.txt",
}

# ---------------------------------------------------------------------
# 1. Reconstrucao da proveniencia (mesma logica de runner.py/discovery.py)
# ---------------------------------------------------------------------
prov = ProvenanceStore()

seed_urls = [canonicalize(u.strip()) for u in SEEDS.read_text(encoding="utf-8").splitlines() if u.strip()]
for su in seed_urls:
    prov.add_seed(su)

n_discoveries = 0
with DISCOVERIES.open(encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        lr = LinkRecord(
            target_url=canonicalize(d["target_url"]),
            source_url=d.get("source_url", ""),
            source_title=d.get("source_title", ""),
            source_depth=d.get("source_depth", 0),
            target_depth=d.get("target_depth", 0),
            anchor_text=d.get("anchor_text", ""),
            link_title=d.get("link_title", ""),
            surrounding_text=d.get("surrounding_text", ""),
        )
        prov.add_link(lr, seed_origins=d.get("seed_origins", []))
        n_discoveries += 1

print(f"Seeds: {len(seed_urls)}  |  Descobertas processadas: {n_discoveries}  |  "
      f"URLs com proveniencia: {len(prov.to_dict())}")

# ---------------------------------------------------------------------
# 2. Carregar gold do piloto (166 URLs ACCEPT/REJECT)
# ---------------------------------------------------------------------
gold = {}
with GOLD.open(encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        lbl = r["final_label"].strip().upper()
        if lbl in ("ACCEPT", "REJECT"):
            gold[canonicalize(r["url"])] = lbl

print(f"Gold piloto (ACCEPT/REJECT): {len(gold)} URLs")

matched = sum(1 for u in gold if u in prov.to_dict() or u in seed_urls)
print(f"URLs do gold com proveniencia reconstruida (contexto disponivel, mesmo que vazio): {matched}/{len(gold)}")

# ---------------------------------------------------------------------
# 3. Calcular candidate_text e score para as 3 variantes (mesma formula de
#    EmbeddingScorer.score, reutilizando a classe real do projeto)
# ---------------------------------------------------------------------
results = {}
for variant, rep_path in REP_TEXTS.items():
    rep_text = rep_path.read_text(encoding="utf-8").strip()
    scorer = EmbeddingScorer(domain=DOMAIN, representative_text=rep_text, threshold=0.18)
    scorer._model.max_seq_length = 128  # fiel ao default historico (nao 512)

    rows = []
    for url, label in gold.items():
        ctx = prov.context_for(url, depth=0)
        anchor = ctx.anchor_text()
        context_text = ctx.embedding_context()
        decision, details = scorer.score(url, anchor_text=anchor, context_text=context_text)
        score = details["score_embedding"]
        rows.append((url, score, label == "ACCEPT"))

    results[variant] = rows
    out_csv = OUT / f"scores_url_piloto_{variant}.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["url", "score_embedding_url", "gold_accept"])
        for url, score, is_accept in rows:
            w.writerow([url, f"{score:.6f}", int(is_accept)])
    print(f"[{variant}] {len(rows)} URLs pontuadas -> {out_csv.name}")

# ---------------------------------------------------------------------
# 4. Varredura de limiar F1-otimo por variante (mesmo metodo documentado:
#    varredura + F1 maximo sobre o conjunto de calibracao)
# ---------------------------------------------------------------------
def metrics_at(rows, thr):
    tp=fp=fn=tn=0
    for _, score, is_accept in rows:
        pred = score >= thr
        if pred and is_accept: tp+=1
        elif pred and not is_accept: fp+=1
        elif not pred and is_accept: fn+=1
        else: tn+=1
    prec = tp/(tp+fp) if (tp+fp) else 0.0
    rec  = tp/(tp+fn) if (tp+fn) else 0.0
    f1   = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
    return prec, rec, f1, tp, fp, fn, tn

summary_path = OUT / "resumo_recalibracao_url.md"
with summary_path.open("w", encoding="utf-8") as out:
    out.write("# Recalibracao complementar MiniLM -- estagio URL (2026-08-29)\n\n")
    out.write("Metodo: varredura de limiar (passo 0.002) sobre as mesmas 166 URLs do piloto "
               "de calibracao original (`pilot_gold.csv`), com contexto de proveniencia "
               "reconstruido a partir de `discoveries_1783788383541.jsonl` (execucao final "
               "do piloto, 2026-07-11). max_seq_length=128 (fiel ao valor historico).\n\n")
    out.write("| Variante | Limiar F1-otimo | Precision | Recall | F1 | tp | fp | fn | tn | n |\n")
    out.write("|---|---|---|---|---|---|---|---|---|---|\n")
    for variant, rows in results.items():
        best = max((metrics_at(rows, t/1000) + (t/1000,) for t in range(0, 1001, 2)), key=lambda x: x[2])
        p, r_, f1, tp, fp, fn, tn, thr = best
        out.write(f"| {variant} | {thr:.3f} | {p:.4f} | {r_:.4f} | {f1:.4f} | {tp} | {fp} | {fn} | {tn} | {len(rows)} |\n")
        print(f"[{variant}] limiar F1-otimo={thr:.3f}  P={p:.4f} R={r_:.4f} F1={f1:.4f}  (n={len(rows)})")

    # valor de referencia: limiar historico 0.18 aplicado a cada variante
    out.write("\n## Comparacao com o limiar historico congelado (0.18), aplicado as 3 variantes\n\n")
    out.write("| Variante | Precision@0.18 | Recall@0.18 | F1@0.18 |\n|---|---|---|---|\n")
    for variant, rows in results.items():
        p, r_, f1, *_ = metrics_at(rows, 0.18)
        out.write(f"| {variant} | {p:.4f} | {r_:.4f} | {f1:.4f} |\n")

print(f"\nResumo salvo em: {summary_path}")
