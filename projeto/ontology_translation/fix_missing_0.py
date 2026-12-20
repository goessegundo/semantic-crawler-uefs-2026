import json

chunk = json.load(open("chunk_0.json", encoding="utf-8"))
out = json.load(open("output_0.json", encoding="utf-8"))
missing = [s for s in chunk if s not in out]

def normalize(s):
    return "".join(c for c in s if not (0x00 <= ord(c) <= 0x1f) and ord(c) != 0xFFFD and not (0x80 <= ord(c) <= 0x9f))

norm_out = {normalize(k): (k, v) for k, v in out.items()}

fixed = 0
still_missing = []
for m in missing:
    nm = normalize(m)
    if nm in norm_out:
        orig_key, val = norm_out[nm]
        out[m] = val
        fixed += 1
    else:
        still_missing.append(m)

print("fixed:", fixed, "still_missing:", len(still_missing))
for s in still_missing:
    print("MISSING:", repr(s))

with open("output_0.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
