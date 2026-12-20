import rdflib, json, re
from collections import defaultdict

SRC = r"<USER_HOME>\Documentos\MESTRADO\Orientação Professor Doutor João Batista\Ontology\autism-merged.owl"

TRANSLATE_PREDICATES = {
    "http://www.w3.org/2000/01/rdf-schema#label",
    "http://www.w3.org/2000/01/rdf-schema#comment",
    "http://purl.org/autism-ontology/1.0/autism-rules.owl#has_definition",
    "http://purl.org/autism-ontology/1.0/autism-rules.owl#concept_preffered_name",
    "http://purl.org/autism-ontology/1.0/autism-rules.owl#synonyms",
    "http://purl.org/autism-ontology/1.0/assessment-result.owl#isRequired",
    "http://purl.org/autism-ontology/1.0/assessment-result.owl#usedIn",
    "http://purl.org/dc/elements/1.1/description",
    "http://purl.org/autism-ontology/1.0/autism-rules.owl#has_exposure",
    "http://purl.org/autism-ontology/1.0/autism-rules.owl#has_exposure_class",
    "http://purl.org/autism-ontology/1.0/autism-rules.owl#has_exposure_time",
    "http://purl.org/autism-ontology/1.0/autism-rules.owl#has_subject",
    "http://purl.org/autism-ontology/1.0/autism-rules.owl#has_risk_factor",
    "http://purl.org/autism-ontology/1.0/autism-rules.owl#has_comorbidity_given_autism",
    "http://purl.org/autism-ontology/1.0/autism-rules.owl#has_autism_given_comorbidity",
}

g = rdflib.Graph()
g.parse(SRC, format="xml")

by_pred = defaultdict(set)
for s, p, o in g:
    if isinstance(o, rdflib.Literal) and str(p) in TRANSLATE_PREDICATES:
        by_pred[str(p)].add(str(o))

total_unique = set()
for p, vals in by_pred.items():
    total_unique |= vals
    print(f"{p}: {len(vals)} unique values")

print("\nTOTAL UNIQUE STRINGS TO TRANSLATE:", len(total_unique))

# dump all unique strings to a json list for translation
with open(r"<PROJECT_ROOT>\ontology_translation\unique_strings.json", "w", encoding="utf-8") as f:
    json.dump(sorted(total_unique), f, ensure_ascii=False, indent=0)

# also dump per-predicate for inspection
with open(r"<PROJECT_ROOT>\ontology_translation\by_predicate.json", "w", encoding="utf-8") as f:
    json.dump({p: sorted(v) for p, v in by_pred.items()}, f, ensure_ascii=False, indent=0)
