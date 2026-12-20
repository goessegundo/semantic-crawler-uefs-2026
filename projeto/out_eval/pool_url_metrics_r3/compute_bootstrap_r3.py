"""
Rodada 3 -- Bootstrap pareado estratificado (gold ACCEPT/REJECT) para as duas
comparacoes inter-familias definidas na Rodada 2:
  1. deepseek_geral x gemini_ontologia
  2. deepseek_geral x ollama_ontologia

SOMENTE LEITURA. Nao reexecuta classificadores, nao altera gold nem
experimento_04_pool_url, nao refaz McNemar/Rodada 1. Le exclusivamente:
  - out_eval/gold_humano/gold_final_pool_408.csv
  - experimento_04_pool_url/<approach>/decisions_pool_url.csv

Metodo:
  - Universo: as mesmas 309 URLs tematicas (gold ACCEPT+REJECT) das rodadas
    anteriores, particionadas em dois estratos fixos: ACCEPT (n=129) e
    REJECT (n=180).
  - B=10000 replicas. Em cada replica, dentro de CADA estrato, resample com
    reposicao do MESMO TAMANHO do estrato original (129 e 180
    respectivamente), sorteando indices (nao URLs independentes por
    classificador) -- o mesmo indice sorteado e usado para recuperar a
    predicao de AMBOS os classificadores (A e B) e o gold daquela URL,
    preservando o pareamento e a proporcao gold ACCEPT/REJECT em cada
    replica (= a Rodada 1: 129/180 fixos por construcao).
  - Em cada replica, calcula-se TP/FP/FN/TN por classificador (juntando os
    dois estratos reamostrados), depois Precision/Recall/F1 de A e de B, e a
    diferenca (A-B) para cada metrica.
  - IC95%: percentil 2.5/97.5 da distribuicao das 10000 diferencas.
  - Estabilidade: proporcao de replicas com diff>0 e diff<0 (NAO e p-valor).
  - BA e MCC tambem sao registrados nos artefatos (complementares), mas nao
    ocupam a interpretacao principal.
  - Seed fixa e documentada: numpy.random.default_rng(20260807) -- reutilizada
    para as duas comparacoes, com Generators independentes por comparacao
    (mesma seed base, streams distintos via spawn) para reprodutibilidade.

Gera, em out_eval/pool_url_metrics_r3/:
  - bootstrap_r3.csv    (tabela resumida: observado, media/mediana bootstrap,
                          IC95%, proporcao diff>0/diff<0, por metrica e par)
  - bootstrap_r3.json   (mesmo conteudo + metadados do metodo/seed)
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(r"<PROJECT_ROOT>")
GOLD_PATH = ROOT / "out_eval" / "gold_humano" / "gold_final_pool_408.csv"
EXP_DIR = ROOT / "experimento_04_pool_url"
OUT_DIR = ROOT / "out_eval" / "pool_url_metrics_r3"

B = 10_000
BASE_SEED = 20260807

# ---------------------------------------------------------------------------
# 1. Gold + estratos (mesmo universo das rodadas 1/2)
# ---------------------------------------------------------------------------
with GOLD_PATH.open(encoding="utf-8") as f:
    gold_rows = list(csv.DictReader(f))
assert len(gold_rows) == 408
gold_by_url = {r["url"].strip(): r["gold_final"].strip().upper() for r in gold_rows}

accept_urls = sorted(u for u, g in gold_by_url.items() if g == "ACCEPT")
reject_urls = sorted(u for u, g in gold_by_url.items() if g == "REJECT")
assert len(accept_urls) == 129
assert len(reject_urls) == 180
thematic_urls = accept_urls + reject_urls
assert len(thematic_urls) == 309

# ---------------------------------------------------------------------------
# 2. Predicoes das abordagens necessarias
# ---------------------------------------------------------------------------
NEEDED = [
    "llm_deepseek_representativo_google_geral",
    "llm_gemini_representativo_ontologia",
    "llm_ollama_gemma2_representativo_ontologia",
]
pred_by_approach = {}
for aid in NEEDED:
    csv_path = EXP_DIR / aid / "decisions_pool_url.csv"
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 408
    by_url = {r["url"].strip(): r["decision"] for r in rows}
    for u in thematic_urls:
        assert by_url[u] in ("ACCEPT", "REJECT")
    pred_by_approach[aid] = by_url

# Vetores binarios (1=ACCEPT previsto, 0=REJECT previsto) e gold, na ordem
# accept_urls + reject_urls -- indices 0..128 = gold ACCEPT, 129..308 = gold REJECT
gold_vec = np.array([1] * len(accept_urls) + [0] * len(reject_urls), dtype=np.int64)
n_accept = len(accept_urls)
n_reject = len(reject_urls)

def pred_vector(aid):
    return np.array(
        [1 if pred_by_approach[aid][u] == "ACCEPT" else 0 for u in thematic_urls],
        dtype=np.int64,
    )

pred_vectors = {aid: pred_vector(aid) for aid in NEEDED}

# ---------------------------------------------------------------------------
# 3. Metricas a partir de vetores binarios (pred, gold)
# ---------------------------------------------------------------------------
def metrics_from_vectors(pred, gold):
    tp = int(np.sum((pred == 1) & (gold == 1)))
    fp = int(np.sum((pred == 1) & (gold == 0)))
    fn = int(np.sum((pred == 0) & (gold == 1)))
    tn = int(np.sum((pred == 0) & (gold == 0)))
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 and not math.isnan(precision) and not math.isnan(recall) else float("nan")
    accuracy = (tp + tn) / len(gold)
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    ba = (recall + specificity) / 2 if not math.isnan(recall) and not math.isnan(specificity) else float("nan")
    mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / mcc_den if mcc_den else float("nan")
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall, f1=f1,
                accuracy=accuracy, specificity=specificity, ba=ba, mcc=mcc)

# ---------------------------------------------------------------------------
# 4. Bootstrap pareado estratificado
# ---------------------------------------------------------------------------
def bootstrap_pair(aid_a, aid_b, seed):
    """Retorna dict com observado, distribuicoes bootstrap (arrays) e sumario
    para precision/recall/f1/ba/mcc, diferenca A-B."""
    pred_a_full = pred_vectors[aid_a]
    pred_b_full = pred_vectors[aid_b]

    obs_a = metrics_from_vectors(pred_a_full, gold_vec)
    obs_b = metrics_from_vectors(pred_b_full, gold_vec)
    observed = {
        "precision": obs_a["precision"] - obs_b["precision"],
        "recall": obs_a["recall"] - obs_b["recall"],
        "f1": obs_a["f1"] - obs_b["f1"],
        "ba": obs_a["ba"] - obs_b["ba"],
        "mcc": obs_a["mcc"] - obs_b["mcc"],
    }

    rng = np.random.default_rng(seed)
    diffs = {k: np.empty(B, dtype=np.float64) for k in ("precision", "recall", "f1", "ba", "mcc")}

    idx_accept_all = np.arange(0, n_accept)
    idx_reject_all = np.arange(n_accept, n_accept + n_reject)

    for i in range(B):
        samp_accept = rng.choice(idx_accept_all, size=n_accept, replace=True)
        samp_reject = rng.choice(idx_reject_all, size=n_reject, replace=True)
        samp_idx = np.concatenate([samp_accept, samp_reject])

        gold_s = gold_vec[samp_idx]
        pred_a_s = pred_a_full[samp_idx]
        pred_b_s = pred_b_full[samp_idx]

        ma = metrics_from_vectors(pred_a_s, gold_s)
        mb = metrics_from_vectors(pred_b_s, gold_s)

        diffs["precision"][i] = ma["precision"] - mb["precision"]
        diffs["recall"][i] = ma["recall"] - mb["recall"]
        diffs["f1"][i] = ma["f1"] - mb["f1"]
        diffs["ba"][i] = ma["ba"] - mb["ba"]
        diffs["mcc"][i] = ma["mcc"] - mb["mcc"]

    summary = {}
    for k, arr in diffs.items():
        arr_valid = arr[~np.isnan(arr)]
        n_valid = len(arr_valid)
        n_nan = B - n_valid
        mean_ = float(np.mean(arr_valid)) if n_valid else float("nan")
        median_ = float(np.median(arr_valid)) if n_valid else float("nan")
        ci_lo = float(np.percentile(arr_valid, 2.5)) if n_valid else float("nan")
        ci_hi = float(np.percentile(arr_valid, 97.5)) if n_valid else float("nan")
        prop_pos = float(np.mean(arr_valid > 0)) if n_valid else float("nan")
        prop_neg = float(np.mean(arr_valid < 0)) if n_valid else float("nan")
        prop_zero = float(np.mean(arr_valid == 0)) if n_valid else float("nan")
        ic_inclui_zero = bool(ci_lo <= 0 <= ci_hi) if n_valid else None
        summary[k] = dict(
            observado=round(observed[k], 6) if not math.isnan(observed[k]) else None,
            bootstrap_media=round(mean_, 6) if not math.isnan(mean_) else None,
            bootstrap_mediana=round(median_, 6) if not math.isnan(median_) else None,
            ic95_lo=round(ci_lo, 6) if not math.isnan(ci_lo) else None,
            ic95_hi=round(ci_hi, 6) if not math.isnan(ci_hi) else None,
            prop_diff_maior_0=round(prop_pos, 4) if not math.isnan(prop_pos) else None,
            prop_diff_menor_0=round(prop_neg, 4) if not math.isnan(prop_neg) else None,
            prop_diff_igual_0=round(prop_zero, 4) if not math.isnan(prop_zero) else None,
            n_replicas_validas=n_valid,
            n_replicas_nan=n_nan,
            ic95_inclui_zero=ic_inclui_zero,
        )

    return dict(
        A=aid_a, B=aid_b,
        seed_entropy=int(seed.entropy), seed_spawn_key=list(seed.spawn_key),
        n_boot=B,
        observado_A=obs_a, observado_B=obs_b,
        diffs_summary=summary,
    )

# streams independentes reprodutiveis a partir da mesma seed base (SeedSequence.spawn)
ss = np.random.SeedSequence(BASE_SEED)
seed_gemini, seed_ollama = ss.spawn(2)

result_gemini = bootstrap_pair(
    "llm_deepseek_representativo_google_geral", "llm_gemini_representativo_ontologia", seed_gemini)
result_ollama = bootstrap_pair(
    "llm_deepseek_representativo_google_geral", "llm_ollama_gemma2_representativo_ontologia", seed_ollama)

results = [
    ("deepseek_geral_x_gemini_ontologia", result_gemini),
    ("deepseek_geral_x_ollama_ontologia", result_ollama),
]

# ---------------------------------------------------------------------------
# 5. Persistencia
# ---------------------------------------------------------------------------
csv_fields = [
    "label", "A", "B", "metrica", "observado", "bootstrap_media", "bootstrap_mediana",
    "ic95_lo", "ic95_hi", "ic95_inclui_zero", "prop_diff_maior_0", "prop_diff_menor_0",
    "prop_diff_igual_0", "n_replicas_validas", "n_replicas_nan",
]
with (OUT_DIR / "bootstrap_r3.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=csv_fields)
    w.writeheader()
    for label, res in results:
        for metrica, s in res["diffs_summary"].items():
            row = {"label": label, "A": res["A"], "B": res["B"], "metrica": metrica}
            row.update(s)
            w.writerow(row)

json_out = {
    "metodo": (
        "Bootstrap pareado estratificado por gold (ACCEPT n=129, REJECT n=180); "
        "B=10000 replicas; em cada replica, resample com reposicao dentro de cada "
        "estrato preservando o tamanho original do estrato; o mesmo indice "
        "reamostrado e usado para recuperar a predicao de ambos os classificadores "
        "e o gold da URL, preservando o pareamento; diferenca = metrica(A) - metrica(B); "
        "IC95% = percentil 2.5/97.5 da distribuicao bootstrap das diferencas."
    ),
    "seed_base": BASE_SEED,
    "seed_scheme": "np.random.SeedSequence(20260807).spawn(2) -> streams independentes por comparacao",
    "B": B,
    "n_tematico": 309,
    "n_accept": n_accept,
    "n_reject": n_reject,
    "comparisons": {label: res for label, res in results},
}
with (OUT_DIR / "bootstrap_r3.json").open("w", encoding="utf-8") as f:
    json.dump(json_out, f, ensure_ascii=False, indent=2)

# ---------------------------------------------------------------------------
# 6. Impressao no console
# ---------------------------------------------------------------------------
for label, res in results:
    print(f"=== {label} (A={res['A']}, B={res['B']}, seed_entropy={res['seed_entropy']}, "
          f"spawn_key={res['seed_spawn_key']}) ===")
    for metrica in ("precision", "recall", "f1", "ba", "mcc"):
        s = res["diffs_summary"][metrica]
        print(f"  {metrica:10s} obs={s['observado']:+.4f}  boot_media={s['bootstrap_media']:+.4f}  "
              f"boot_mediana={s['bootstrap_mediana']:+.4f}  IC95%=[{s['ic95_lo']:+.4f}, {s['ic95_hi']:+.4f}]  "
              f"inclui_zero={s['ic95_inclui_zero']}  P(>0)={s['prop_diff_maior_0']:.4f}  P(<0)={s['prop_diff_menor_0']:.4f}")
    print()

print("Arquivos gerados em:", OUT_DIR)
for p in ("bootstrap_r3.csv", "bootstrap_r3.json"):
    print(" -", OUT_DIR / p)
