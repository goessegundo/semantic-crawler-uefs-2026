import json, collections, csv, statistics
from urllib.parse import urlparse

BASE = "coleta_definitiva_final"
RID = "1787558816390"
decisions_path = f"{BASE}/decisions_{RID}.jsonl"
discoveries_path = f"{BASE}/discoveries_{RID}.jsonl"

def domain_of(url):
    try:
        return urlparse(url).netloc
    except Exception:
        return None

rows = []
with open(decisions_path, encoding='utf-8') as f:
    for line in f:
        rows.append(json.loads(line))
n_total = len(rows)

# ---------- 1. per-depth structural table ----------
disc_new_by_target_depth = collections.Counter()
with open(discoveries_path, encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        if r.get('is_new'):
            disc_new_by_target_depth[r.get('target_depth')] += 1

by_depth = {}
for depth in [0, 1, 2, 3]:
    d_rows = [r for r in rows if r['depth'] == depth]
    valid = [r for r in d_rows if r.get('post_status') == 'COMPLETED' and r.get('post_decision') in ('ACCEPT', 'REJECT')]
    accept = sum(1 for r in valid if r['post_decision'] == 'ACCEPT')
    reject = sum(1 for r in valid if r['post_decision'] == 'REJECT')
    n_valid = len(valid)
    robots = sum(1 for r in d_rows if r.get('download_status') == 'SKIPPED_ROBOTS')
    dlf = sum(1 for r in d_rows if r.get('download_status') == 'FAILED')
    postf = sum(1 for r in d_rows if r.get('post_status') == 'FAILED')
    pre_rej = sum(1 for r in d_rows if r.get('pre_decision') == 'REJECT')
    indisp = robots + dlf + postf
    by_depth[depth] = {
        'processed': len(d_rows), 'page_accept': accept, 'page_reject': reject,
        'n_valid': n_valid, 'HR': accept / n_valid if n_valid else None,
        'indisponivel': indisp, 'pre_reject': pre_rej,
        'novas_descobertas_proximo_depth': disc_new_by_target_depth.get(depth + 1, 0),
    }

print("=== POR DEPTH ===")
for d, v in by_depth.items():
    print(d, v)
print("depth4 (descoberto, nao visitado):", disc_new_by_target_depth.get(4, 0))

# ---------- 2. domain composition by depth (top10 by n_valid) ----------
def domain_stats_for_depth(depth):
    d_rows = [r for r in rows if r['depth'] == depth]
    valid = [r for r in d_rows if r.get('post_status') == 'COMPLETED' and r.get('post_decision') in ('ACCEPT', 'REJECT')]
    dom_n = collections.Counter()
    dom_a = collections.Counter()
    dom_r = collections.Counter()
    for r in valid:
        dom = domain_of(r['url'])
        dom_n[dom] += 1
        if r['post_decision'] == 'ACCEPT':
            dom_a[dom] += 1
        else:
            dom_r[dom] += 1
    top10 = dom_n.most_common(10)
    out = []
    for dom, n in top10:
        out.append({'depth': depth, 'domain': dom, 'n_valid': n, 'accept': dom_a[dom], 'reject': dom_r[dom],
                     'HR': dom_a[dom] / n if n else None})
    total_accept_depth = sum(dom_a.values())
    return out, dom_a, total_accept_depth

domains_by_depth_rows = []
depth3_dom_a = None
depth3_total_accept = None
for depth in [1, 2, 3]:
    out, dom_a, total_accept = domain_stats_for_depth(depth)
    domains_by_depth_rows.extend(out)
    if depth == 3:
        depth3_dom_a = dom_a
        depth3_total_accept = total_accept
    print(f"--- depth {depth} top10 domains (by n_valid) ---")
    for row in out:
        print(row)

# participation of depth3 top domains in total depth3 Page ACCEPT
top10_depth3 = [r for r in domains_by_depth_rows if r['depth'] == 3]
top10_depth3_accept_sum = sum(r['accept'] for r in top10_depth3)
print("\ndepth3 total Page ACCEPT:", depth3_total_accept)
print("depth3 top10-domain Page ACCEPT sum:", top10_depth3_accept_sum,
      "share:", top10_depth3_accept_sum / depth3_total_accept)

# ---------- 3. frontier ----------
processed_urls = set(r['url'] for r in rows)
target_urls_new = {}
with open(discoveries_path, encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        if r.get('is_new'):
            target_urls_new[r['target_url']] = r.get('target_depth')

frontier = {u: d for u, d in target_urls_new.items() if u not in processed_urls}
frontier_by_depth = collections.Counter(frontier.values())
print("\nfrontier total:", len(frontier))
print("frontier by depth:", dict(frontier_by_depth))

dom_frontier = collections.Counter()
for u in frontier:
    dom_frontier[domain_of(u)] += 1
top10_frontier = dom_frontier.most_common(10)
top10_frontier_sum = sum(n for _, n in top10_frontier)
print("top10 frontier domains:", top10_frontier)
print("top10 frontier share:", top10_frontier_sum / len(frontier))

# ---------- 4. deciles ----------
decile_size = n_total / 10
deciles = []
cum_processed = 0
cum_accept = 0
for i in range(10):
    lo = int(round(i * decile_size))
    hi = int(round((i + 1) * decile_size))
    chunk = rows[lo:hi]
    valid = [r for r in chunk if r.get('post_status') == 'COMPLETED' and r.get('post_decision') in ('ACCEPT', 'REJECT')]
    accept = sum(1 for r in valid if r['post_decision'] == 'ACCEPT')
    reject = sum(1 for r in valid if r['post_decision'] == 'REJECT')
    cum_processed += len(chunk)
    cum_accept += accept
    deciles.append({
        'decil': i + 1, 'urls_processadas': len(chunk),
        'page_accept': accept, 'page_reject': reject,
        'n_valid': len(valid), 'HR': accept / len(valid) if valid else None,
        'corpus_acumulado': cum_accept, 'novas_paginas_corpus': accept,
        'processadas_acumuladas': cum_processed,
    })

print("\n=== DECIS ===")
for d in deciles:
    print(d)

# frontier accumulated per decile: cumulative unique new discoveries attributed to visits within this decile range minus cumulative processed
disc_by_visit = collections.defaultdict(int)
with open(discoveries_path, encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        if r.get('is_new'):
            disc_by_visit[r['discovering_visit_id']] += 1

cum_new = 0
for i, d in enumerate(deciles):
    lo = int(round(i * decile_size))
    hi = int(round((i + 1) * decile_size))
    chunk = rows[lo:hi]
    new_this_decile = sum(disc_by_visit.get(r['visit_id'], 0) for r in chunk)
    cum_new += new_this_decile
    d['novas_descobertas_decil'] = new_this_decile
    d['frontier_acumulada_aprox'] = cum_new - d['processadas_acumuladas']

print("\n=== DECIS COM FRONTIER APROX ===")
for d in deciles:
    print(d)

# ---------- 5. branching / expanding pages check ----------
source_urls = set()
link_counts = collections.Counter()
with open(discoveries_path, encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        source_urls.add(r['source_url'])
        link_counts[r['source_url']] += 1

page_accept_urls = set(r['url'] for r in rows if r.get('post_decision') == 'ACCEPT')
print("\nsource_urls (expanding pages):", len(source_urls))
print("page_accept_urls:", len(page_accept_urls))
print("source_urls subset of page_accept_urls:", source_urls.issubset(page_accept_urls))
print("page_accept without any discovery event:", len(page_accept_urls - source_urls))

vals = sorted(link_counts.values())
def pct(p):
    idx = min(len(vals) - 1, int(len(vals) * p))
    return vals[idx]
print("branching: n=", len(vals), "mean=", statistics.mean(vals), "median=", statistics.median(vals),
      "p95=", pct(0.95), "max=", vals[-1])

# ---------- write CSVs ----------
with open('out_eval/e2e_resultados_finais/estrutura_por_depth.csv', 'w', newline='', encoding='utf-8') as f:
    fn = ['depth', 'processed', 'page_accept', 'page_reject', 'n_valid', 'HR', 'indisponivel', 'pre_reject', 'novas_descobertas_proximo_depth']
    w = csv.DictWriter(f, fieldnames=fn)
    w.writeheader()
    for depth, v in by_depth.items():
        row = dict(v)
        row['depth'] = depth
        w.writerow(row)

with open('out_eval/e2e_resultados_finais/dominios_por_depth.csv', 'w', newline='', encoding='utf-8') as f:
    fn = ['depth', 'domain', 'n_valid', 'accept', 'reject', 'HR']
    w = csv.DictWriter(f, fieldnames=fn)
    w.writeheader()
    for row in domains_by_depth_rows:
        w.writerow(row)

with open('out_eval/e2e_resultados_finais/frontier_final_dominios.csv', 'w', newline='', encoding='utf-8') as f:
    fn = ['domain', 'n_frontier']
    w = csv.DictWriter(f, fieldnames=fn)
    w.writeheader()
    for dom, n in dom_frontier.most_common(30):
        w.writerow({'domain': dom, 'n_frontier': n})

with open('out_eval/e2e_resultados_finais/evolucao_decis.csv', 'w', newline='', encoding='utf-8') as f:
    fn = ['decil', 'urls_processadas', 'page_accept', 'page_reject', 'n_valid', 'HR',
          'corpus_acumulado', 'novas_paginas_corpus', 'processadas_acumuladas',
          'novas_descobertas_decil', 'frontier_acumulada_aprox']
    w = csv.DictWriter(f, fieldnames=fn)
    w.writeheader()
    for d in deciles:
        w.writerow(d)

summary = {
    'by_depth': by_depth,
    'depth4_discovered_not_visited': disc_new_by_target_depth.get(4, 0),
    'domains_by_depth': domains_by_depth_rows,
    'depth3_total_page_accept': depth3_total_accept,
    'depth3_top10_domain_accept_sum': top10_depth3_accept_sum,
    'depth3_top10_domain_accept_share': top10_depth3_accept_sum / depth3_total_accept,
    'frontier_total': len(frontier),
    'frontier_by_depth': dict(frontier_by_depth),
    'top10_frontier_domains': top10_frontier,
    'top10_frontier_share': top10_frontier_sum / len(frontier),
    'deciles': deciles,
    'branching': {'n_expanding_pages': len(vals), 'mean': statistics.mean(vals), 'median': statistics.median(vals),
                  'p95': pct(0.95), 'max': vals[-1]},
    'source_urls_count': len(source_urls),
    'page_accept_urls_count': len(page_accept_urls),
    'source_subset_of_accept': source_urls.issubset(page_accept_urls),
    'page_accept_without_discovery': len(page_accept_urls - source_urls),
}
with open('out_eval/e2e_resultados_finais/rodada5_estrutural_raw.json', 'w', encoding='utf-8') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

print("\nDONE")
