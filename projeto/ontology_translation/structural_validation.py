# -*- coding: utf-8 -*-
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
import rdflib
from rdflib import RDF, RDFS, OWL, URIRef, BNode, Literal
from collections import Counter, defaultdict

SRC = r"<USER_HOME>\Documentos\MESTRADO\Orientação Professor Doutor João Batista\Ontology\autism-merged.owl"
OUT = r"<PROJECT_ROOT>\dominio_ptbr_v2.owl"

SWRL = rdflib.Namespace("http://www.w3.org/2003/11/swrl#")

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
    "http://purl.org/autism-ontology/1.0/autism-rules.owl#has_risk_factor",
    "http://purl.org/autism-ontology/1.0/autism-rules.owl#has_comorbidity_given_autism",
    "http://purl.org/autism-ontology/1.0/autism-rules.owl#has_autism_given_comorbidity",
}

print("Carregando grafos...")
g1 = rdflib.Graph(); g1.parse(SRC, format="xml")
g2 = rdflib.Graph(); g2.parse(OUT, format="xml")
print("original:", len(g1), "triplas | traduzida:", len(g2), "triplas")

report = []

def section(title):
    report.append("\n" + "=" * 70)
    report.append(title)
    report.append("=" * 70)

# 1) IRIs (URIRef terms usados em qualquer posição)
def all_iris(g):
    s = set()
    for t in g:
        for term in t:
            if isinstance(term, URIRef):
                s.add(str(term))
    return s

section("1) IRIs (URIRef) usadas no grafo")
iris1, iris2 = all_iris(g1), all_iris(g2)
print("iris original:", len(iris1), "| iris traduzida:", len(iris2))
report.append(f"IRIs originais: {len(iris1)} | IRIs traduzidas: {len(iris2)}")
report.append(f"Conjuntos idênticos: {iris1 == iris2}")
report.append(f"Só no original: {sorted(iris1 - iris2)[:20]}")
report.append(f"Só na traduzida: {sorted(iris2 - iris1)[:20]}")

# 2) Classes
section("2) Classes")
classes1_named = set(s for s in g1.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef))
classes2_named = set(s for s in g2.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef))
classes1_anon = [s for s in g1.subjects(RDF.type, OWL.Class) if isinstance(s, BNode)]
classes2_anon = [s for s in g2.subjects(RDF.type, OWL.Class) if isinstance(s, BNode)]
report.append(f"Classes nomeadas: original={len(classes1_named)} traduzida={len(classes2_named)} identicas={classes1_named==classes2_named}")
report.append(f"Classes anonimas (expressoes owl:Class via blank node): original={len(classes1_anon)} traduzida={len(classes2_anon)}")

# 3) Properties
section("3) Propriedades (Object/Data/Annotation)")
for label, cls in [("ObjectProperty", OWL.ObjectProperty), ("DatatypeProperty", OWL.DatatypeProperty), ("AnnotationProperty", OWL.AnnotationProperty)]:
    p1 = set(s for s in g1.subjects(RDF.type, cls) if isinstance(s, URIRef))
    p2 = set(s for s in g2.subjects(RDF.type, cls) if isinstance(s, URIRef))
    report.append(f"{label}: original={len(p1)} traduzida={len(p2)} identicas={p1==p2}")

# 4) Individuals
section("4) Indivíduos nomeados")
ind1 = set(s for s in g1.subjects(RDF.type, OWL.NamedIndividual) if isinstance(s, URIRef))
ind2 = set(s for s in g2.subjects(RDF.type, OWL.NamedIndividual) if isinstance(s, URIRef))
report.append(f"NamedIndividual: original={len(ind1)} traduzida={len(ind2)} identicos={ind1==ind2}")

# 5) subClassOf hierarquia (apenas entre classes nomeadas)
section("5) Hierarquia subClassOf (classes nomeadas)")
sc1 = set((s, o) for s, o in g1.subject_objects(RDFS.subClassOf) if isinstance(s, URIRef) and isinstance(o, URIRef))
sc2 = set((s, o) for s, o in g2.subject_objects(RDFS.subClassOf) if isinstance(s, URIRef) and isinstance(o, URIRef))
report.append(f"pares subClassOf (nomeada->nomeada): original={len(sc1)} traduzida={len(sc2)} identicos={sc1==sc2}")
sc1_anon_count = sum(1 for s, o in g1.subject_objects(RDFS.subClassOf) if isinstance(o, BNode))
sc2_anon_count = sum(1 for s, o in g2.subject_objects(RDFS.subClassOf) if isinstance(o, BNode))
report.append(f"subClassOf apontando p/ restrição anônima: original={sc1_anon_count} traduzida={sc2_anon_count}")

# 6) Restrictions - assinatura estrutural (onProperty, tipo, alvo) ignorando blank node id
section("6) Restrições OWL (assinatura onProperty+tipo+alvo)")
REST_PREDS = [OWL.someValuesFrom, OWL.allValuesFrom, OWL.hasValue]

def restriction_signatures(g):
    sigs = Counter()
    for r in g.subjects(RDF.type, OWL.Restriction):
        onprop = g.value(r, OWL.onProperty)
        for pred in REST_PREDS:
            val = g.value(r, pred)
            if val is not None:
                val_key = str(val) if isinstance(val, (URIRef, Literal)) else "BNODE"
                sigs[(str(onprop), str(pred), val_key)] += 1
    return sigs

rsig1 = restriction_signatures(g1)
rsig2 = restriction_signatures(g2)
report.append(f"total restrições c/ assinatura: original={sum(rsig1.values())} traduzida={sum(rsig2.values())}")
report.append(f"multiset de assinaturas identico: {rsig1 == rsig2}")
if rsig1 != rsig2:
    diff1 = rsig1 - rsig2
    diff2 = rsig2 - rsig1
    report.append(f"  só no original: {list(diff1.items())[:10]}")
    report.append(f"  só na traduzida: {list(diff2.items())[:10]}")

# 7) equivalentClass / disjointWith (entre nomeadas)
section("7) equivalentClass / disjointWith (classes nomeadas)")
for predname, pred in [("equivalentClass", OWL.equivalentClass), ("disjointWith", OWL.disjointWith)]:
    e1 = set((s, o) for s, o in g1.subject_objects(pred) if isinstance(s, URIRef) and isinstance(o, URIRef))
    e2 = set((s, o) for s, o in g2.subject_objects(pred) if isinstance(s, URIRef) and isinstance(o, URIRef))
    report.append(f"{predname} (nomeada->nomeada): original={len(e1)} traduzida={len(e2)} identicos={e1==e2}")

# 8) domain/range
section("8) rdfs:domain / rdfs:range")
for predname, pred in [("domain", RDFS.domain), ("range", RDFS.range)]:
    d1 = set(g1.subject_objects(pred))
    d2 = set(g2.subject_objects(pred))
    report.append(f"{predname}: original={len(d1)} traduzida={len(d2)} identicos={d1==d2}")

# 9) subPropertyOf / inverseOf
section("9) subPropertyOf / inverseOf")
for predname, pred in [("subPropertyOf", RDFS.subPropertyOf), ("inverseOf", OWL.inverseOf)]:
    d1 = set(g1.subject_objects(pred))
    d2 = set(g2.subject_objects(pred))
    report.append(f"{predname}: original={len(d1)} traduzida={len(d2)} identicos={d1==d2}")

# 10) SWRL rules - assinatura canonica de corpo/cabeca
section("10) Regras SWRL")

def collection_to_list(g, head):
    items = []
    seen = set()
    node = head
    while node is not None and node != RDF.nil and node not in seen:
        seen.add(node)
        first = g.value(node, RDF.first)
        items.append(first)
        node = g.value(node, RDF.rest)
    return items

def atom_signature(g, atom):
    parts = []
    for p, o in sorted(g.predicate_objects(atom), key=lambda po: str(po[0])):
        if p == RDF.type:
            continue
        if isinstance(o, (URIRef, Literal)):
            parts.append((str(p), str(o)))
        else:
            parts.append((str(p), "BNODE"))
    return tuple(sorted(parts))

def rule_signatures(g):
    sigs = Counter()
    rule_type = SWRL.Imp
    for rule in g.subjects(RDF.type, rule_type):
        body_head = g.value(rule, SWRL.body)
        head_head = g.value(rule, SWRL.head)
        body_atoms = tuple(sorted(atom_signature(g, a) for a in collection_to_list(g, body_head))) if body_head else ()
        head_atoms = tuple(sorted(atom_signature(g, a) for a in collection_to_list(g, head_head))) if head_head else ()
        sigs[(body_atoms, head_atoms)] += 1
    return sigs

n_rules1 = len(set(g1.subjects(RDF.type, SWRL.Imp)))
n_rules2 = len(set(g2.subjects(RDF.type, SWRL.Imp)))
report.append(f"numero de regras swrl:Imp: original={n_rules1} traduzida={n_rules2}")
rsigs1 = rule_signatures(g1)
rsigs2 = rule_signatures(g2)
report.append(f"assinaturas de regras (corpo+cabeca canonizados) identicas: {rsigs1 == rsigs2}")
if rsigs1 != rsigs2:
    report.append(f"  regras só no original: {len(rsigs1 - rsigs2)}")
    report.append(f"  regras só na traduzida: {len(rsigs2 - rsigs1)}")

# 11) Literais fora do conjunto traduzivel devem ser IDENTICOS (valor a valor)
section("11) Literais NAO traduziveis - devem ser byte-identicos")

def non_translatable_literal_multiset(g):
    c = Counter()
    for s, p, o in g:
        if isinstance(o, Literal) and str(p) not in TRANSLATE_PREDICATES:
            c[(str(p), str(o))] += 1
    return c

nt1 = non_translatable_literal_multiset(g1)
nt2 = non_translatable_literal_multiset(g2)
report.append(f"total literais nao-traduziveis: original={sum(nt1.values())} traduzida={sum(nt2.values())}")
report.append(f"multiset identico (mesmo valor, mesma contagem): {nt1 == nt2}")
if nt1 != nt2:
    diff1 = nt1 - nt2
    diff2 = nt2 - nt1
    report.append(f"  só no original (até 15): {list(diff1.items())[:15]}")
    report.append(f"  só na traduzida (até 15): {list(diff2.items())[:15]}")

# 12) Literais traduziveis: predicados usados devem ser os mesmos, apenas valores mudam
section("12) Literais traduziveis - predicados usados identicos, apenas conteudo muda")
t1_preds = set(str(p) for s, p, o in g1 if isinstance(o, Literal) and str(p) in TRANSLATE_PREDICATES)
t2_preds = set(str(p) for s, p, o in g2 if isinstance(o, Literal) and str(p) in TRANSLATE_PREDICATES)
report.append(f"predicados traduziveis usados: original={len(t1_preds)} traduzida={len(t2_preds)} identicos={t1_preds==t2_preds}")
t1_count = sum(1 for s, p, o in g1 if isinstance(o, Literal) and str(p) in TRANSLATE_PREDICATES)
t2_count = sum(1 for s, p, o in g2 if isinstance(o, Literal) and str(p) in TRANSLATE_PREDICATES)
report.append(f"ocorrencias de literais traduziveis: original={t1_count} traduzida={t2_count}")

# 13) Contagem total de triplas por tipo (literal vs nao-literal) para fechamento de contas
section("13) Fechamento de contas")
lit1 = sum(1 for s, p, o in g1 if isinstance(o, Literal))
lit2 = sum(1 for s, p, o in g2 if isinstance(o, Literal))
nonlit1 = len(g1) - lit1
nonlit2 = len(g2) - lit2
report.append(f"triplas literais: original={lit1} traduzida={lit2}")
report.append(f"triplas nao-literais (estrutura pura): original={nonlit1} traduzida={nonlit2} identicas_em_qtde={nonlit1==nonlit2}")

print("\n".join(report))
with open(r"<PROJECT_ROOT>\ontology_translation\structural_validation_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
