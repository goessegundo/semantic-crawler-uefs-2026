import json, collections, csv, os

BASE = "coleta_definitiva_final"
RID = "1787558816390"

decisions_path = f"{BASE}/decisions_{RID}.jsonl"
downloads_path = f"{BASE}/downloads_{RID}.jsonl"
discoveries_path = f"{BASE}/discoveries_{RID}.jsonl"
structured_path = f"{BASE}/structured_{RID}.jsonl"
ledger_path = f"{BASE}/llm_ledger_{RID}.jsonl"
pages_dir = f"{BASE}/pages_{RID}"

out = {}

# --- decisions.jsonl ---
n=0
pre_decision = collections.Counter()
pre_status = collections.Counter()
post_decision = collections.Counter()
post_status = collections.Counter()
download_status = collections.Counter()
download_reason = collections.Counter()
depth_counter = collections.Counter()
stored_count = 0
expanded_count = 0
html_path_set = set()
html_path_count = 0
post_run_count = 0
url_set = set()
visit_id_set = set()
dup_visit = 0

with open(decisions_path, encoding='utf-8') as f:
    for line in f:
        n += 1
        r = json.loads(line)
        pre_decision[r.get('pre_decision','')] += 1
        pre_status[r.get('pre_status','')] += 1
        post_decision[r.get('post_decision','')] += 1
        post_status[r.get('post_status','')] += 1
        download_status[r.get('download_status','')] += 1
        if r.get('download_status') == 'FAILED':
            download_reason[r.get('download_reason','')] += 1
        depth_counter[r.get('depth')] += 1
        if r.get('stored'): stored_count += 1
        if r.get('expanded'): expanded_count += 1
        hp = r.get('html_path','')
        if hp:
            html_path_count += 1
            html_path_set.add(hp)
        if r.get('post_status') and r.get('post_status') != 'NOT_RUN':
            post_run_count += 1
        vid = r.get('visit_id')
        if vid in visit_id_set:
            dup_visit += 1
        visit_id_set.add(vid)
        url_set.add(r.get('url'))

out['decisions_total_lines'] = n
out['decisions_unique_visit_id'] = len(visit_id_set)
out['decisions_dup_visit_id'] = dup_visit
out['decisions_unique_url'] = len(url_set)
out['pre_decision_counts'] = dict(pre_decision)
out['pre_status_counts'] = dict(pre_status)
out['post_decision_counts'] = dict(post_decision)
out['post_status_counts'] = dict(post_status)
out['download_status_counts'] = dict(download_status)
out['download_failed_reason_counts'] = dict(download_reason)
out['depth_counts'] = {str(k): v for k, v in sorted(depth_counter.items(), key=lambda x: (x[0] is None, x[0]))}
out['stored_true_count'] = stored_count
out['expanded_true_count'] = expanded_count
out['html_path_nonempty_count'] = html_path_count
out['html_path_unique_count'] = len(html_path_set)
out['post_run_count_(post_status_not_NOT_RUN)'] = post_run_count

# --- pages dir ---
if os.path.isdir(pages_dir):
    files = os.listdir(pages_dir)
    out['pages_dir_file_count'] = len(files)
else:
    out['pages_dir_file_count'] = None

# --- downloads.jsonl ---
n=0
dl_status = collections.Counter()
with open(downloads_path, encoding='utf-8') as f:
    for line in f:
        n+=1
        r=json.loads(line)
        dl_status[r.get('status', r.get('download_status',''))] += 1
out['downloads_jsonl_total_lines'] = n
out['downloads_jsonl_status_counts'] = dict(dl_status)

# --- discoveries.jsonl ---
n=0
unique_urls = set()
unique_canonical = set()
with open(discoveries_path, encoding='utf-8') as f:
    for line in f:
        n+=1
        r=json.loads(line)
        u = r.get('url') or r.get('discovered_url')
        c = r.get('canonical_url')
        if u: unique_urls.add(u)
        if c: unique_canonical.add(c)
out['discoveries_jsonl_total_lines'] = n
out['discoveries_unique_url'] = len(unique_urls)
out['discoveries_unique_canonical_url'] = len(unique_canonical)

# --- structured.jsonl ---
n=0
with open(structured_path, encoding='utf-8') as f:
    for line in f:
        n+=1
out['structured_jsonl_total_lines'] = n

# --- llm_ledger.jsonl ---
n=0
call_ids = set()
dup_call_id = 0
stage_counter = collections.Counter()
with open(ledger_path, encoding='utf-8') as f:
    for line in f:
        n+=1
        r = json.loads(line)
        cid = r.get('call_id') or r.get('id')
        if cid is not None:
            if cid in call_ids:
                dup_call_id += 1
            call_ids.add(cid)
        stage = r.get('stage') or r.get('call_type') or r.get('kind')
        stage_counter[stage] += 1
out['ledger_total_lines'] = n
out['ledger_unique_call_id'] = len(call_ids)
out['ledger_dup_call_id'] = dup_call_id
out['ledger_stage_counts'] = dict(stage_counter)

with open("out_eval/e2e_resultados_finais/rodada1_raw_counts.json", "w", encoding='utf-8') as f:
    json.dump(out, f, indent=2, ensure_ascii=False)

print(json.dumps(out, indent=2, ensure_ascii=False))
