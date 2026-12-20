import json, collections

path = "coleta_definitiva_final/discoveries_1787558816390.jsonl"
decisions_path = "coleta_definitiva_final/decisions_1787558816390.jsonl"

n = 0
target_urls_all = set()
is_new_true = 0
is_new_false = 0
depth_of_new = collections.Counter()
links_per_source = collections.Counter()
tunnel_true = 0

with open(path, encoding='utf-8') as f:
    for line in f:
        n += 1
        r = json.loads(line)
        tu = r.get('target_url')
        target_urls_all.add(tu)
        if r.get('is_new'):
            is_new_true += 1
            depth_of_new[r.get('target_depth')] += 1
        else:
            is_new_false += 1
        if r.get('discovered_via_tunnel'):
            tunnel_true += 1
        links_per_source[r.get('source_url')] += 1

print('total discovery events:', n)
print('unique target_url (raw string):', len(target_urls_all))
print('is_new=True events:', is_new_true)
print('is_new=False (duplicate) events:', is_new_false)
print('tunnel discoveries:', tunnel_true)
print('depth distribution of is_new=True target_depth:', dict(sorted(depth_of_new.items(), key=lambda x:(x[0] is None,x[0]))))

vals = sorted(links_per_source.values())
import statistics
print('links-per-source-page stats: n_pages=', len(vals))
if vals:
    print('mean', statistics.mean(vals), 'median', statistics.median(vals))
    def pct(p):
        idx = min(len(vals)-1, int(len(vals)*p))
        return vals[idx]
    print('p90', pct(0.90), 'p95', pct(0.95), 'p99', pct(0.99), 'max', vals[-1])

# processed urls from decisions
processed = set()
with open(decisions_path, encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        processed.add(r.get('url'))
print('processed unique urls (decisions):', len(processed))

# frontier = discovered unique minus processed
discovered_unique = target_urls_all | processed  # union just in case seeds excluded
print('union discovered_target U processed:', len(discovered_unique))
frontier = target_urls_all - processed
print('frontier (target_url not in processed):', len(frontier))
