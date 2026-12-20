import json, collections, csv, statistics

BASE = "coleta_definitiva_final"
RID = "1787558816390"
ledger_path = f"{BASE}/llm_ledger_{RID}.jsonl"
decisions_path = f"{BASE}/decisions_{RID}.jsonl"

n = 0
call_ids = set()
dup_call_id = 0
stage_counter = collections.Counter()
status_counter = collections.Counter()

by_stage = collections.defaultdict(lambda: {
    'n': 0, 'input_tokens': 0, 'cache_hit_tokens': 0, 'cache_miss_tokens': 0,
    'output_tokens': 0, 'estimated_cost': 0.0, 'estimated_cost_actual': 0.0,
    'estimated_cost_budget': 0.0,
    'cache_hit_none': 0, 'cache_miss_none': 0,
})

total = {
    'input_tokens': 0, 'cache_hit_tokens': 0, 'cache_miss_tokens': 0,
    'output_tokens': 0, 'estimated_cost': 0.0, 'estimated_cost_actual': 0.0,
    'estimated_cost_budget': 0.0,
}

rows_out = []

with open(ledger_path, encoding='utf-8') as f:
    for line in f:
        n += 1
        r = json.loads(line)
        cid = r.get('call_id')
        if cid in call_ids:
            dup_call_id += 1
        call_ids.add(cid)
        stage = r.get('stage')
        stage_counter[stage] += 1
        status_counter[r.get('status')] += 1

        it = r.get('input_tokens') or 0
        ch = r.get('cache_hit_tokens')
        cm = r.get('cache_miss_tokens')
        ot = r.get('output_tokens') or 0
        ec = r.get('estimated_cost') or 0.0
        eca = r.get('estimated_cost_actual') or 0.0
        ecb = r.get('estimated_cost_budget') or 0.0

        d = by_stage[stage]
        d['n'] += 1
        d['input_tokens'] += it
        d['output_tokens'] += ot
        if ch is None:
            d['cache_hit_none'] += 1
        else:
            d['cache_hit_tokens'] += ch
        if cm is None:
            d['cache_miss_none'] += 1
        else:
            d['cache_miss_tokens'] += cm
        d['estimated_cost'] += ec
        d['estimated_cost_actual'] += eca
        d['estimated_cost_budget'] += ecb

        total['input_tokens'] += it
        total['output_tokens'] += ot
        total['cache_hit_tokens'] += (ch or 0)
        total['cache_miss_tokens'] += (cm or 0)
        total['estimated_cost'] += ec
        total['estimated_cost_actual'] += eca
        total['estimated_cost_budget'] += ecb

print("total ledger lines:", n)
print("unique call_id:", len(call_ids), "dup:", dup_call_id)
print("stage counts:", dict(stage_counter))
print("status counts:", dict(status_counter))
print()
for stage, d in by_stage.items():
    print(f"--- stage={stage} ---")
    for k, v in d.items():
        print(f"  {k}: {v}")
print()
print("TOTAL:")
for k, v in total.items():
    print(f"  {k}: {v}")

print()
print("check: pre + post =", by_stage['pre']['n'] + by_stage['post']['n'])

# Confirm 10173 pre + 3353 post = 13526
assert by_stage['pre']['n'] == 10173
assert by_stage['post']['n'] == 3353
assert by_stage['pre']['n'] + by_stage['post']['n'] == 13526

# cost per call / per url
n_url_calls = by_stage['pre']['n']
n_page_calls = by_stage['post']['n']
n_processed_urls = 10173  # from decisions

summary = {
    'ledger_total_lines': n,
    'ledger_unique_call_id': len(call_ids),
    'ledger_dup_call_id': dup_call_id,
    'stage_counts': dict(stage_counter),
    'status_counts': dict(status_counter),
    'by_stage': {k: v for k, v in by_stage.items()},
    'total': total,
    'n_processed_urls': n_processed_urls,
    'cost_budget_per_url': total['estimated_cost_budget'] / n_processed_urls,
    'cost_actual_per_url': total['estimated_cost_actual'] / n_processed_urls,
    'cost_budget_per_call': total['estimated_cost_budget'] / n,
    'cost_actual_per_call': total['estimated_cost_actual'] / n,
    'cost_budget_per_url_call': by_stage['pre']['estimated_cost_budget'] / n_url_calls,
    'cost_actual_per_url_call': by_stage['pre']['estimated_cost_actual'] / n_url_calls,
    'cost_budget_per_page_call': by_stage['post']['estimated_cost_budget'] / n_page_calls,
    'cost_actual_per_page_call': by_stage['post']['estimated_cost_actual'] / n_page_calls,
    'page_over_url_call_ratio': n_page_calls / n_url_calls,
}

with open("out_eval/e2e_resultados_finais/rodada2_financeiro_raw.json", "w", encoding='utf-8') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print()
print("SUMMARY:")
print(json.dumps({k: v for k, v in summary.items() if k not in ('by_stage',)}, indent=2, ensure_ascii=False))
