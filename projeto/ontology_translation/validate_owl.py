import rdflib

SRC = r"<USER_HOME>\Documentos\MESTRADO\Orientação Professor Doutor João Batista\Ontology\autism-merged.owl"
OUT = r"<USER_HOME>\Documentos\MESTRADO\Orientação Professor Doutor João Batista\Ontology\autism-merged-ptbr-v2.owl"

g_src = rdflib.Graph()
g_src.parse(SRC, format="xml")

g_out = rdflib.Graph()
g_out.parse(OUT, format="xml")

print("original triples:", len(g_src))
print("translated triples:", len(g_out))

classes_src = set(g_src.subjects(rdflib.RDF.type, rdflib.OWL.Class))
classes_out = set(g_out.subjects(rdflib.RDF.type, rdflib.OWL.Class))
print("classes original:", len(classes_src), "translated:", len(classes_out), "same set:", classes_src == classes_out)

props_src = set(g_src.subjects(rdflib.RDF.type, rdflib.OWL.ObjectProperty)) | set(g_src.subjects(rdflib.RDF.type, rdflib.OWL.DatatypeProperty))
props_out = set(g_out.subjects(rdflib.RDF.type, rdflib.OWL.ObjectProperty)) | set(g_out.subjects(rdflib.RDF.type, rdflib.OWL.DatatypeProperty))
print("properties original:", len(props_src), "translated:", len(props_out), "same set:", props_src == props_out)

individuals_src = set(g_src.subjects(rdflib.RDF.type, rdflib.OWL.NamedIndividual))
individuals_out = set(g_out.subjects(rdflib.RDF.type, rdflib.OWL.NamedIndividual))
print("individuals original:", len(individuals_src), "translated:", len(individuals_out), "same set:", individuals_src == individuals_out)

# check non-literal (structural) triples are identical between the two graphs
def structural_triples(g):
    return set((s, p, o) for s, p, o in g if not isinstance(o, rdflib.Literal))

struct_src = structural_triples(g_src)
struct_out = structural_triples(g_out)
print("structural (non-literal) triples original:", len(struct_src), "translated:", len(struct_out))
print("structural triples identical:", struct_src == struct_out)
if struct_src != struct_out:
    print("only in original:", len(struct_src - struct_out))
    print("only in translated:", len(struct_out - struct_src))
    for t in list(struct_src - struct_out)[:10]:
        print("  -", t)
