import json, collections, csv, math
from scipy import stats as sps

BASE = "coleta_definitiva_final"
RID = "1787558816390"
decisions_path = f"{BASE}/decisions_{RID}.jsonl"

def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return (None, None)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    halfwidth = (z * math.sqrt((p * (1 - p) / n) + (z**2 / (4 * n**2)))) / denom
    return (max(0.0, center - halfwidth), min(1.0, center + halfwidth))

def clopper_pearson_ci(k, n, alpha=0.05):
    if n == 0:
        return (None, None)
    lo = 0.0 if k == 0 else sps.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else sps.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return (lo, hi)

rows = []
with open(decisions_path, encoding='utf-8') as f:
    for line in f:
        rows.append(json.loads(line))

n_total = len(rows)

# --- global thematic-valid universe ---
valid = [r for r in rows if r.get('post_status') == 'COMPLETED' and r.get('post_decision') in ('ACCEPT', 'REJECT')]
accept = sum(1 for r in valid if r['post_decision'] == 'ACCEPT')
reject = sum(1 for r in valid if r['post_decision'] == 'REJECT')
n_valid = len(valid)

print("=== GLOBAL ===")
print("n_valid:", n_valid, "accept:", accept, "reject:", reject)
assert accept == 2356
assert reject == 997
assert n_valid == 3353

HR = accept / n_valid
IR = reject / n_valid
print("HR:", HR, "IR:", IR, "HR+IR:", HR + IR)

wilson_hr = wilson_ci(accept, n_valid)
wilson_ir = wilson_ci(reject, n_valid)
cp_hr = clopper_pearson_ci(accept, n_valid)
cp_ir = clopper_pearson_ci(reject, n_valid)
print("Wilson HR 95%:", wilson_hr)
print("Wilson IR 95%:", wilson_ir)
print("Clopper-Pearson HR 95%:", cp_hr)
print("Clopper-Pearson IR 95%:", cp_ir)

results = {'global': {
    'n_valid': n_valid, 'accept': accept, 'reject': reject,
    'HR': HR, 'IR': IR, 'HR_plus_IR': HR + IR,
    'wilson_HR_95': wilson_hr, 'wilson_IR_95': wilson_ir,
    'clopper_pearson_HR_95': cp_hr, 'clopper_pearson_IR_95': cp_ir,
}}

# --- by depth ---
by_depth = {}
for depth in [0, 1, 2, 3]:
    dvalid = [r for r in valid if r['depth'] == depth]
    da = sum(1 for r in dvalid if r['post_decision'] == 'ACCEPT')
    dr = sum(1 for r in dvalid if r['post_decision'] == 'REJECT')
    dn = len(dvalid)
    dhr = da / dn if dn else None
    dir_ = dr / dn if dn else None
    w = wilson_ci(da, dn)
    cp = clopper_pearson_ci(da, dn)
    # unavailable at this depth (processed at depth but not valid)
    depth_all = [r for r in rows if r['depth'] == depth]
    depth_processed = len(depth_all)
    depth_unavail = depth_processed - dn - sum(1 for r in depth_all if r.get('pre_decision') == 'REJECT') - sum(1 for r in depth_all if r.get('download_status') == 'SKIPPED_ROBOTS')
    by_depth[depth] = {
        'processed_at_depth': depth_processed,
        'pre_reject_at_depth': sum(1 for r in depth_all if r.get('pre_decision') == 'REJECT'),
        'robots_skip_at_depth': sum(1 for r in depth_all if r.get('download_status') == 'SKIPPED_ROBOTS'),
        'download_failed_at_depth': sum(1 for r in depth_all if r.get('download_status') == 'FAILED'),
        'post_failed_at_depth': sum(1 for r in depth_all if r.get('post_status') == 'FAILED'),
        'n_valid': dn, 'accept': da, 'reject': dr,
        'HR': dhr, 'IR': dir_,
        'wilson_HR_95': w, 'clopper_pearson_HR_95': cp,
    }
    print(f"depth={depth}: n_valid={dn} accept={da} reject={dr} HR={dhr} wilson={w}")

results['by_depth'] = by_depth

# --- pre-download effectiveness (operational, from URL ACCEPT) ---
url_accept_rows = [r for r in rows if r.get('pre_decision') == 'ACCEPT']
n_url_accept = len(url_accept_rows)
valid_from_url_accept = [r for r in url_accept_rows if r.get('post_status') == 'COMPLETED' and r.get('post_decision') in ('ACCEPT', 'REJECT')]
page_accept_from_ua = sum(1 for r in valid_from_url_accept if r['post_decision'] == 'ACCEPT')
page_reject_from_ua = sum(1 for r in valid_from_url_accept if r['post_decision'] == 'REJECT')
robots_from_ua = sum(1 for r in url_accept_rows if r.get('download_status') == 'SKIPPED_ROBOTS')
dl_failed_from_ua = sum(1 for r in url_accept_rows if r.get('download_status') == 'FAILED')
post_failed_from_ua = sum(1 for r in url_accept_rows if r.get('post_status') == 'FAILED')
n_valid_from_ua = len(valid_from_url_accept)

pre_download_eff = {
    'url_accept_total': n_url_accept,
    'valid_page_decision_from_url_accept': n_valid_from_ua,
    'page_accept_from_url_accept': page_accept_from_ua,
    'page_reject_from_url_accept': page_reject_from_ua,
    'robots_skip_from_url_accept': robots_from_ua,
    'download_failed_from_url_accept': dl_failed_from_ua,
    'post_failed_from_url_accept': post_failed_from_ua,
    'unavailable_total_from_url_accept': robots_from_ua + dl_failed_from_ua + post_failed_from_ua,
    'proportion_page_accept_among_valid': page_accept_from_ua / n_valid_from_ua if n_valid_from_ua else None,
    'proportion_unavailable_after_url_accept': (robots_from_ua + dl_failed_from_ua + post_failed_from_ua) / n_url_accept,
    'proportion_robots_after_url_accept': robots_from_ua / n_url_accept,
}
print()
print("=== PRE-DOWNLOAD EFFECTIVENESS ===")
print(json.dumps(pre_download_eff, indent=2, ensure_ascii=False))
results['pre_download_effectiveness'] = pre_download_eff

# --- by domain (top 10 by n_valid) ---
from urllib.parse import urlparse
def domain_of(url):
    try:
        return urlparse(url).netloc
    except Exception:
        return None

domain_counter = collections.Counter()
domain_accept = collections.Counter()
domain_reject = collections.Counter()
for r in valid:
    dom = domain_of(r['url'])
    domain_counter[dom] += 1
    if r['post_decision'] == 'ACCEPT':
        domain_accept[dom] += 1
    else:
        domain_reject[dom] += 1

top10 = domain_counter.most_common(10)
by_domain = []
for dom, n in top10:
    a = domain_accept[dom]
    rj = domain_reject[dom]
    by_domain.append({'domain': dom, 'n_valid': n, 'accept': a, 'reject': rj, 'HR': a / n if n else None})
    print(dom, n, a, rj, a / n)
results['by_domain_top10'] = by_domain

# --- separating unavailability from irrelevance (state table) ---
n_pre_reject = sum(1 for r in rows if r.get('pre_decision') == 'REJECT')
n_robots = sum(1 for r in rows if r.get('download_status') == 'SKIPPED_ROBOTS')
n_dl_failed = sum(1 for r in rows if r.get('download_status') == 'FAILED')
n_post_failed = sum(1 for r in rows if r.get('post_status') == 'FAILED')
state_table = {
    'processed_total': n_total,
    'valid_thematic_decisions': n_valid,
    'valid_page_accept': accept,
    'valid_page_reject': reject,
    'pre_reject': n_pre_reject,
    'robots_skip': n_robots,
    'download_failed': n_dl_failed,
    'post_failed_unavailable': n_post_failed,
}
check_sum = n_valid + n_pre_reject + n_robots + n_dl_failed + n_post_failed
state_table['sum_check'] = check_sum
print()
print("=== STATE TABLE ===")
print(json.dumps(state_table, indent=2, ensure_ascii=False))
results['state_table'] = state_table

# --- complementary operational ratios ---
n_downloads_completed = sum(1 for r in rows if r.get('download_status') == 'COMPLETED')
complementary = {
    'page_accept_over_downloads_completed': accept / n_downloads_completed,
    'page_accept_over_processed': accept / n_total,
    'page_accept_over_url_accept': accept / n_url_accept,
}
print()
print("=== COMPLEMENTARY (NOT HR) ===")
print(json.dumps(complementary, indent=2, ensure_ascii=False))
results['complementary_operational'] = complementary

with open('out_eval/e2e_resultados_finais/rodada4_efetividade_raw.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, indent=2, ensure_ascii=False, default=str)

# CSV for by_domain
with open('out_eval/e2e_resultados_finais/hr_por_dominio_top10.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['domain', 'n_valid', 'accept', 'reject', 'HR'])
    w.writeheader()
    for row in by_domain:
        w.writerow(row)

# CSV for by_depth
with open('out_eval/e2e_resultados_finais/hr_por_depth.csv', 'w', newline='', encoding='utf-8') as f:
    fieldnames = ['depth', 'processed_at_depth', 'pre_reject_at_depth', 'robots_skip_at_depth',
                  'download_failed_at_depth', 'post_failed_at_depth', 'n_valid', 'accept', 'reject', 'HR', 'IR']
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    for depth, d in by_depth.items():
        row = {k: d.get(k) for k in fieldnames if k != 'depth'}
        row['depth'] = depth
        w.writerow(row)

print("\nDONE")
