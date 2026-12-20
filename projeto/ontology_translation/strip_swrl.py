# -*- coding: utf-8 -*-
"""Remove SWRL rule axioms (swrl:Imp e suas listas/atoms) de um OWL, mantendo TBox/ABox intactos,
para permitir checagem de consistencia via HermiT (que nao suporta builtins SWRL)."""
import sys
import rdflib
from rdflib import RDF

SWRL = rdflib.Namespace("http://www.w3.org/2003/11/swrl#")
SWRLA = rdflib.Namespace("http://swrl.stanford.edu/ontologies/3.3/swrla.owl#")

src = sys.argv[1]
dst = sys.argv[2]

g = rdflib.Graph()
g.parse(src, format="xml")
print("triplas antes:", len(g))

rules = list(g.subjects(RDF.type, SWRL.Imp))
print("regras swrl:Imp encontradas:", len(rules))

def collect_closure(g, node, seen):
    if node in seen:
        return
    seen.add(node)
    for p, o in g.predicate_objects(node):
        if isinstance(o, rdflib.BNode):
            collect_closure(g, o, seen)

to_remove_nodes = set()
for r in rules:
    collect_closure(g, r, to_remove_nodes)

removed_triples = 0
for node in to_remove_nodes:
    for t in list(g.triples((node, None, None))):
        g.remove(t)
        removed_triples += 1
    for t in list(g.triples((None, None, node))):
        g.remove(t)
        removed_triples += 1

# remove isRuleEnabled orphan triples (subject already removed above if it was the rule bnode/individual)
print("triplas removidas:", removed_triples)
print("triplas depois:", len(g))

g.serialize(destination=dst, format="xml")
print("salvo em:", dst)
