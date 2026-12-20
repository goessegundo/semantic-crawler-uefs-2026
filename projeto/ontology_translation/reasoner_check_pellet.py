# -*- coding: utf-8 -*-
import sys
import io
import time
import json

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import owlready2
import owlready2.reasoning
from owlready2 import get_ontology, sync_reasoner_pellet, OwlReadyInconsistentOntologyError

owlready2.reasoning.JAVA_MEMORY = 800
owlready2.JAVA_MEMORY = 800

path = sys.argv[1]
label = sys.argv[2]
out_json = sys.argv[3]

result = {"label": label, "path": path, "reasoner": "pellet"}

t0 = time.time()
onto = get_ontology(f"file://{path}").load()
result["load_time_s"] = round(time.time() - t0, 1)
result["n_classes"] = len(list(onto.classes()))
print(f"[{label}] carregado em {result['load_time_s']}s | classes={result['n_classes']}")
sys.stdout.flush()

t0 = time.time()
consistent = None
reasoner_ran = False
error_msg = None
try:
    with onto:
        sync_reasoner_pellet(infer_property_values=False, infer_data_property_values=False, debug=2)
    consistent = True
    reasoner_ran = True
except OwlReadyInconsistentOntologyError as e:
    consistent = False
    reasoner_ran = True
    error_msg = str(e)
except Exception as e:
    error_msg = f"{type(e).__name__}: {e}"

result["reasoner_time_s"] = round(time.time() - t0, 1)
result["reasoner_ran"] = reasoner_ran
result["consistent"] = consistent
result["error"] = error_msg

if reasoner_ran and consistent:
    nothing = owlready2.owl.Nothing
    unsatisfiable = [c for c in list(onto.classes()) if nothing in c.equivalent_to]
    result["unsatisfiable_classes"] = [str(c.iri) for c in unsatisfiable]
    inferred_pairs = set()
    for c in onto.classes():
        for parent in c.is_a:
            if isinstance(parent, owlready2.ThingClass):
                inferred_pairs.add((str(c.iri), str(parent.iri)))
    result["n_inferred_named_subclass_pairs"] = len(inferred_pairs)
else:
    result["unsatisfiable_classes"] = None
    result["n_inferred_named_subclass_pairs"] = None

print(f"[{label}] reasoner_ran={reasoner_ran} time={result['reasoner_time_s']}s consistent={consistent} error={error_msg}")

with open(out_json, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
