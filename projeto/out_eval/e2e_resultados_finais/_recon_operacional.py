import json, collections, statistics, os

BASE = "coleta_definitiva_final"
RID = "1787558816390"
decisions_path = f"{BASE}/decisions_{RID}.jsonl"
downloads_path = f"{BASE}/downloads_{RID}.jsonl"
ledger_path = f"{BASE}/llm_ledger_{RID}.jsonl"
structured_path = f"{BASE}/structured_{RID}.jsonl"
pages_dir = f"{BASE}/pages_{RID}"
manifest_path = f"{BASE}/manifest_{RID}.json"
repo_path = f"{BASE}/repository.db"
checkpoint_path = f"{BASE}/checkpoint.json"

def pctl(sorted_vals, p):
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * p))
    return sorted_vals[idx]

def stats(vals, label):
    if not vals:
        return {'label': label, 'n': 0}
    s = sorted(vals)
    return {
        'label': label, 'n': len(s), 'sum': sum(s),
        'mean': statistics.mean(s), 'median': statistics.median(s),
        'p75': pctl(s, 0.75), 'p90': pctl(s, 0.90), 'p95': pctl(s, 0.95), 'p99': pctl(s, 0.99),
        'min': s[0], 'max': s[-1],
    }

# ---- Load decisions ----
rows = []
with open(decisions_path, encoding='utf-8') as f:
    for line in f:
        rows.append(json.loads(line))

n_total = len(rows)

t_ms_vals = [r['t_ms'] for r in rows if r.get('pre_status') == 'COMPLETED']
download_ms_vals = [r['download_ms'] for r in rows if r.get('download_status') in ('COMPLETED', 'FAILED')]
download_ms_completed = [r['download_ms'] for r in rows if r.get('download_status') == 'COMPLETED']
download_ms_failed = [r['download_ms'] for r in rows if r.get('download_status') == 'FAILED']
t_ms_page_vals = [r['t_ms_page'] for r in rows if r.get('post_status') and r.get('post_status') != 'NOT_RUN']
total_url_ms_vals = [r['total_url_ms'] for r in rows]

out = {}
out['t_ms'] = stats(t_ms_vals, 't_ms (pre/URL latency, pre_status=COMPLETED)')
out['download_ms_all_attempted'] = stats(download_ms_vals, 'download_ms (download_status in COMPLETED/FAILED)')
out['download_ms_completed'] = stats(download_ms_completed, 'download_ms (COMPLETED only)')
out['download_ms_failed'] = stats(download_ms_failed, 'download_ms (FAILED only)')
out['t_ms_page'] = stats(t_ms_page_vals, 't_ms_page (post ran, status != NOT_RUN)')
out['total_url_ms'] = stats(total_url_ms_vals, 'total_url_ms (all rows)')

# wall clock
timestamps = [r['timestamp_iso'] for r in rows]
min_ts, max_ts = min(timestamps), max(timestamps)
out['wall_clock'] = {'min_ts': min_ts, 'max_ts': max_ts}

# --- funnel ---
pre_accept = sum(1 for r in rows if r.get('pre_decision') == 'ACCEPT')
pre_reject = sum(1 for r in rows if r.get('pre_decision') == 'REJECT')
dl_completed = sum(1 for r in rows if r.get('download_status') == 'COMPLETED')
dl_failed = sum(1 for r in rows if r.get('download_status') == 'FAILED')
dl_not_run = sum(1 for r in rows if r.get('download_status') == 'NOT_RUN')
dl_skipped_robots = sum(1 for r in rows if r.get('download_status') == 'SKIPPED_ROBOTS')
post_completed = sum(1 for r in rows if r.get('post_status') == 'COMPLETED')
post_failed = sum(1 for r in rows if r.get('post_status') == 'FAILED')
post_not_run = sum(1 for r in rows if r.get('post_status') == 'NOT_RUN')
page_accept = sum(1 for r in rows if r.get('post_decision') == 'ACCEPT')
page_reject = sum(1 for r in rows if r.get('post_decision') == 'REJECT')
stored = sum(1 for r in rows if r.get('stored'))

out['funnel'] = {
    'processed': n_total,
    'pre_accept': pre_accept, 'pre_reject': pre_reject,
    'download_not_run_prereject': dl_not_run,
    'download_skipped_robots': dl_skipped_robots,
    'download_attempted': dl_completed + dl_failed,
    'download_completed': dl_completed, 'download_failed': dl_failed,
    'post_completed_valid': post_completed, 'post_failed_invalid': post_failed, 'post_not_run': post_not_run,
    'page_accept': page_accept, 'page_reject': page_reject,
    'stored_repository': stored,
}

# --- storage ---
def dir_size(path):
    total = 0
    n = 0
    sizes = []
    for f in os.listdir(path):
        fp = os.path.join(path, f)
        if os.path.isfile(fp):
            sz = os.path.getsize(fp)
            total += sz
            n += 1
            sizes.append(sz)
    return total, n, sizes

pages_total_bytes, pages_n, pages_sizes = dir_size(pages_dir)
out['storage'] = {
    'pages_dir_total_bytes': pages_total_bytes,
    'pages_dir_file_count': pages_n,
    'pages_size_stats_bytes': stats(pages_sizes, 'snapshot file size bytes'),
    'structured_jsonl_bytes': os.path.getsize(structured_path),
    'repository_db_bytes': os.path.getsize(repo_path),
    'ledger_bytes': os.path.getsize(ledger_path),
    'checkpoint_bytes': os.path.getsize(checkpoint_path),
    'decisions_jsonl_bytes': os.path.getsize(decisions_path),
    'downloads_jsonl_bytes': os.path.getsize(downloads_path),
}

# --- download reasons / http status ---
dl_fail_reason = collections.Counter()
for r in rows:
    if r.get('download_status') == 'FAILED':
        dl_fail_reason[r.get('download_reason', '')] += 1
out['download_fail_reasons'] = dict(dl_fail_reason)

with open('out_eval/e2e_resultados_finais/rodada3_operacional_raw.json', 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=2, ensure_ascii=False, default=str)

for k, v in out.items():
    print(k, '=>')
    print(json.dumps(v, indent=2, ensure_ascii=False)[:1500])
    print()
