import json
from lxml import etree

SRC = r"<USER_HOME>\Documentos\MESTRADO\Orientação Professor Doutor João Batista\Ontology\autism-merged.owl"
OUT = r"<USER_HOME>\Documentos\MESTRADO\Orientação Professor Doutor João Batista\Ontology\autism-merged-ptbr-v2.owl"
GLOSSARY = r"<PROJECT_ROOT>\ontology_translation\glossary_merged.json"

NS = {
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "dc": "http://purl.org/dc/elements/1.1/",
    "ar": "http://purl.org/autism-ontology/1.0/autism-rules.owl#",
    "asr": "http://purl.org/autism-ontology/1.0/assessment-result.owl#",
}

TRANSLATE_TAGS = {
    f"{{{NS['rdfs']}}}label",
    f"{{{NS['rdfs']}}}comment",
    f"{{{NS['ar']}}}has_definition",
    f"{{{NS['ar']}}}concept_preffered_name",
    f"{{{NS['ar']}}}synonyms",
    f"{{{NS['asr']}}}isRequired",
    f"{{{NS['asr']}}}usedIn",
    f"{{{NS['dc']}}}description",
    f"{{{NS['ar']}}}has_exposure",
    f"{{{NS['ar']}}}has_exposure_class",
    # has_exposure_time e has_subject EXCLUÍDOS: são vocabulário controlado
    # (rdfs:range = owl:oneOf fechado em inglês); traduzir o valor asserido sem
    # traduzir a enumeração quebra a restrição de range (ontologia fica inconsistente).
    f"{{{NS['ar']}}}has_risk_factor",
    f"{{{NS['ar']}}}has_comorbidity_given_autism",
    f"{{{NS['ar']}}}has_autism_given_comorbidity",
}

glossary = json.load(open(GLOSSARY, encoding="utf-8"))

# capture the exact original DOCTYPE block (with entity declarations) verbatim
with open(SRC, "r", encoding="utf-8") as f:
    src_text = f.read()
doctype_start = src_text.index("<!DOCTYPE")
doctype_end = src_text.index("]>", doctype_start) + len("]>")
doctype_block = src_text[doctype_start:doctype_end]

parser = etree.XMLParser(resolve_entities=False, strip_cdata=False, remove_blank_text=False, load_dtd=False)
tree = etree.parse(SRC, parser)
root = tree.getroot()

XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"

total = 0
translated = 0
lang_fixed = 0
not_found = []

for el in root.iter():
    if el.tag in TRANSLATE_TAGS:
        total += 1
        original = el.text if el.text is not None else ""
        if original == "":
            continue
        if original in glossary:
            el.text = glossary[original]
            translated += 1
            lang = el.get(XML_LANG)
            if lang and lang.lower().startswith("en"):
                el.set(XML_LANG, "pt-br")
                lang_fixed += 1
        else:
            not_found.append((el.tag, original[:80]))

print(f"total translatable elements visited: {total}")
print(f"translated: {translated}")
print(f"xml:lang fixed en->pt-br: {lang_fixed}")
print(f"not found in glossary: {len(not_found)}")
for tag, snippet in not_found[:30]:
    print("  MISSING:", tag, repr(snippet))

out_bytes = etree.tostring(tree, xml_declaration=True, encoding="utf-8", doctype=doctype_block)
with open(OUT, "wb") as f:
    f.write(out_bytes)
print("wrote:", OUT, len(out_bytes), "bytes")
