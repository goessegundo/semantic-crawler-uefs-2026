import rdflib
from collections import defaultdict

SRC = r"<USER_HOME>\Documentos\MESTRADO\Orientação Professor Doutor João Batista\Ontology\autism-merged.owl"

g = rdflib.Graph()
g.parse(SRC, format="xml")
print("total triples:", len(g))

samples = defaultdict(list)
counts = defaultdict(int)
for s, p, o in g:
    if isinstance(o, rdflib.Literal):
        counts[str(p)] += 1
        if len(samples[str(p)]) < 6:
            samples[str(p)].append(str(o))

for p in sorted(counts, key=lambda x: -counts[x]):
    print(f"\n=== {p}  (n={counts[p]}) ===")
    for s in samples[p]:
        print("  -", repr(s[:120]))
