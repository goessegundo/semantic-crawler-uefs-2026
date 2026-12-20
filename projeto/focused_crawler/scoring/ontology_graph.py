# ============================================
# ontology_graph.py — Scorer ontológico baseado em grafo
# Combina:
#  - similaridade com domínio (texto)
#  - similaridade com termos da URL
#  - centralidade (PageRank)
#  - distância no grafo entre nós de domínio e de termo
# ============================================

from typing import Dict, List, Iterable
from collections import deque
import re
import math

import networkx as nx
from owlready2 import get_ontology
from rapidfuzz import fuzz

# Stopwords simples em PT para não sujar o domínio com "de", "do", etc.
_PT_STOPWORDS = {
    "de", "da", "do", "das", "dos", "e", "em", "no", "na", "nos", "nas",
    "um", "uma", "uns", "umas", "a", "o", "as", "os", "para", "por",
    "com", "sem", "sobre", "entre"
}

# Tokens que aparecem o tempo todo em URL mas não ajudam a identificar o domínio
_URL_LIXO = {
    "http", "https", "www", "com", "org", "br", "gov", "saude", "health",
    "pt", "en", "www2", "bvs", "search"
}


class GraphOntologyScorer:
    """
    Scorer ontológico baseado em grafo:

    - Constrói um grafo de classes (nós) e relações:
        * subClassOf
        * propriedades de objeto (domain -> range)
    - Usa o domínio (frase completa) para encontrar "nós de domínio"
      com forte alinhamento textual.
    - Usa tokens da URL para encontrar "nós de termo".
    - Calcula:
        * similaridade texto-dom (domínio x labels)
        * similaridade texto-term (tokens URL x labels)
        * centralidade (PageRank)
        * distância no grafo entre nós de domínio e de termo

    - Combina tudo em um score ∈ [0,1], preservando as conexões
      do grafo da ontologia e dando peso forte à proximidade no grafo
      em relação ao conjunto de nós de domínio.
    """

    def __init__(self, owl_path: str, pt_only: bool = False, domain_keywords: Iterable[str] = ()):
        self.owl_path = owl_path
        self.pt_only = pt_only

        # domain_keywords vem do runner como split da string de domínio
        # Ex.: "Transtorno do Espectro Autista Autismo TEA"
        raw_tokens = [t.lower().strip() for t in domain_keywords if t.strip()]
        # Frase completa para comparação por token_set_ratio
        self.domain_phrase = " ".join(raw_tokens)
        # Tokens do domínio, sem stopwords
        self.domain_tokens = [
            t for t in raw_tokens
            if t not in _PT_STOPWORDS
        ]

        # Termos nucleares do domínio TEA/autismo
        core = {
            "autismo", "autista", "transtorno do espectro autista",
            "transtorno do espectro", "tea",
            "asd", "autism", "autistic", "spectrum"
        }
        self.domain_core_terms = sorted(core.union(self.domain_tokens))

        self.G: nx.DiGraph | None = None          # grafo dirigido
        self.Gu: nx.Graph | None = None           # grafo não-direcionado (para shortest_path)
        self.labels: Dict[str, List[str]] = {}    # node_id -> lista de labels (minúsculas)
        self.node_ids: Dict[object, str] = {}     # classe -> node_id
        self.domain_nodes: Dict[str, float] = {}  # node_id -> score dom textual
        self.pagerank: Dict[str, float] = {}      # node_id -> PR
        self._max_pr: float = 1.0                 # normalização PR
        self.dist_to_domain: Dict[str, float] = {}  # node_id -> menor distância até qualquer nó de domínio

        self._load_ontology()

    # -------------------------------------------
    # 1) Carrega ontologia e monta grafo
    # -------------------------------------------
    def _load_ontology(self) -> None:
        onto = get_ontology(self.owl_path).load()
        G = nx.DiGraph()

        # 1.1. classes -> nós + labels
        for c in onto.classes():
            nid = str(c.iri)
            self.node_ids[c] = nid
            G.add_node(nid)

            labels: List[str] = []

            # rdfs:label (se existir)
            for lab in getattr(c, "label", []):
                s = str(lab).strip()
                if not s:
                    continue
                s_low = s.lower()
                if self.pt_only:
                    # Heurística leve para "puxar" mais labels em PT,
                    # mas sem excluir EN à força (para reuso em outros domínios).
                    if any(ch in s_low for ch in ("ã", "õ", "é", "ê", "á", "í", "ó", "ú")) or \
                       any(w in s_low for w in (
                           "transtorno", "autismo", "autista", "fenótipo",
                           "criança", "saúde", "comportamento", "social",
                           "comunicação"
                       )):
                        labels.append(s_low)
                    else:
                        labels.append(s_low)
                else:
                    labels.append(s_low)

            # Nome interno da classe como fallback
            name_low = c.name.lower().replace("_", " ")
            labels.append(name_low)

            self.labels[nid] = labels

        # 1.2. relações subclassOf -> arestas
        classes_set = set(self.node_ids.keys())
        for c in classes_set:
            nid_child = self.node_ids[c]
            for sup in getattr(c, "is_a", []):
                if sup in classes_set:
                    nid_sup = self.node_ids[sup]
                    # c -> sup (child -> parent)
                    G.add_edge(nid_child, nid_sup)

        # 1.3. propriedades de objeto (domain -> range)
        for p in onto.object_properties():
            domains = list(getattr(p, "domain", []) or [])
            ranges = list(getattr(p, "range", []) or [])
            for d in domains:
                for r in ranges:
                    if d in classes_set and r in classes_set:
                        nid_d = self.node_ids[d]
                        nid_r = self.node_ids[r]
                        # tratamos como relação semântica relevante d -> r
                        G.add_edge(nid_d, nid_r)

        self.G = G
        self.Gu = G.to_undirected()

        # 1.4. PageRank no grafo não-direcionado
        if len(G) > 0:
            pr = nx.pagerank(self.Gu, alpha=0.85, max_iter=200, tol=1e-06)
        else:
            pr = {}
        self.pagerank = pr
        self._max_pr = max(pr.values()) if pr else 1.0

        # 1.5. Pré-computa nós de domínio
        self._build_domain_nodes()

        # 1.6. Distância mínima de cada nó até o conjunto de nós de domínio
        self._compute_dist_to_domain()

    # -------------------------------------------
    # 1.5. Seleção dos "nós de domínio"
    # -------------------------------------------
    def _build_domain_nodes(self) -> None:
        """
        Seleciona nós da ontologia cuja similaridade com a frase de domínio
        é alta o suficiente para serem considerados "centrais" do domínio TEA.
        Usa token_set_ratio + presença de termos nucleares.
        """
        dom_nodes: Dict[str, float] = {}
        phrase = self.domain_phrase.strip()
        if not phrase:
            self.domain_nodes = {}
            return

        for nid, labs in self.labels.items():
            best = 0.0
            has_core_hit = False

            for lab in labs:
                # Similaridade geral da frase de domínio com o label
                sim = fuzz.token_set_ratio(phrase, lab) / 100.0
                if sim > best:
                    best = sim

                # Verifica se o label contém explicitamente algum termo nuclear
                for core in self.domain_core_terms:
                    core_l = core.lower()
                    if core_l and core_l in lab:
                        has_core_hit = True

            # Critério menos rígido: basta alinhar razoavelmente com a frase.
            # Se tiver termo nuclear, pode ganhar um pequeno "boost".
            if best >= 0.60:
                if has_core_hit:
                    best = min(1.0, best + 0.15)
                dom_nodes[nid] = best

        self.domain_nodes = dom_nodes

    # -------------------------------------------
    # 1.6. Distância mínima até o conjunto de nós de domínio
    # -------------------------------------------
    def _compute_dist_to_domain(self) -> None:
        """
        Para cada nó do grafo (Gu), calcula a menor distância (em número de arestas)
        até QUALQUER nó de domínio.

        Implementado como BFS multi-fonte:
        - inicializa a fila com todos os nós de domínio com distância 0
        - expande para vizinhos, atualizando distâncias mínimas
        """
        self.dist_to_domain = {}

        if not self.Gu or not self.domain_nodes:
            return

        # inicializa distâncias com infinito
        dist: Dict[str, float] = {nid: math.inf for nid in self.Gu.nodes()}
        q: deque[str] = deque()

        # nós de domínio começam com distância 0
        for d_nid in self.domain_nodes.keys():
            if d_nid in dist:
                dist[d_nid] = 0.0
                q.append(d_nid)

        # BFS multi-fonte
        while q:
            u = q.popleft()
            du = dist[u]
            for v in self.Gu.neighbors(u):
                if dist[v] > du + 1.0:
                    dist[v] = du + 1.0
                    q.append(v)

        # guarda apenas nós com distância finita
        self.dist_to_domain = {
            nid: d for nid, d in dist.items()
            if math.isfinite(d)
        }

    # -------------------------------------------
    # 2) Extrai termos da URL
    # -------------------------------------------
    def _extract_url_terms(self, url: str) -> List[str]:
        """
        Extrai tokens alfabéticos da URL.
        NÃO descarta automaticamente tokens curtos (ex.: 'ama'),
        mas eles só serão usados se tiverem casamento forte com labels.

        Também injeta termos nucleares (autismo, tea, etc.) quando eles
        aparecem dentro de tokens compostos, ex.: 'revistaautismo'.
        """
        base = url.lower()
        parts = re.split(r"[/\-\._:?=&%]+", base)
        parts = [p for p in parts if p.isalpha()]

        # Injeta termos nucleares se aparecerem como substring em tokens longos
        extra_terms: List[str] = []
        for p in parts:
            for core in self.domain_core_terms:
                core_l = core.lower()
                if len(core_l) >= 4 and core_l in p and core_l not in extra_terms:
                    extra_terms.append(core_l)

        tokens = parts + extra_terms

        # Remove lixo óbvio
        clean_tokens = []
        for t in tokens:
            t = t.strip()
            if not t:
                continue
            if t in _PT_STOPWORDS or t in _URL_LIXO:
                continue
            clean_tokens.append(t)

        # dedup mantendo ordem
        seen = set()
        result = []
        for t in clean_tokens:
            if t not in seen:
                seen.add(t)
                result.append(t)

        return result

    # -------------------------------------------
    # 3) Localiza "nós de termo" na ontologia
    # -------------------------------------------
    def _find_term_nodes(self, url_terms: List[str]) -> Dict[str, float]:
        """
        Retorna node_id -> similaridade textual máxima entre os labels
        do nó e os termos da URL.

        Regras:
        - termos com até 3 letras: só aceitamos se forem PALAVRA inteira no label
          (ex.: 'ama' em 'Associação de Amigos do Autista (AMA)').
        - termos com 4+ letras: usamos fuzz.ratio e/ou substring direta.
        - limiar: sim >= 0.60 para considerar um nó como "nó de termo".
        """
        term_nodes: Dict[str, float] = {}
        if not url_terms:
            return term_nodes

        for nid, labs in self.labels.items():
            best = 0.0

            for term in url_terms:
                t = term.lower()
                if t in _PT_STOPWORDS or t in _URL_LIXO:
                    continue

                for lab in labs:
                    lab_low = lab

                    if len(t) <= 3:
                        # Exige match de palavra inteira: evita 'ama' casar com 'amamentação'
                        if re.search(rf"\b{re.escape(t)}\b", lab_low):
                            sim = 1.0
                        else:
                            sim = 0.0
                    else:
                        # Termo mais longo: substring direta é um match muito forte
                        if t in lab_low:
                            sim = 1.0
                        else:
                            sim = fuzz.ratio(t, lab_low) / 100.0

                    if sim > best:
                        best = sim

            # limiar moderado, um pouco mais relaxado
            if best >= 0.60:
                term_nodes[nid] = best

        return term_nodes

    # -------------------------------------------
    # 3b) Extrai termos de texto livre (página)
    # -------------------------------------------
    def _extract_text_terms(self, text: str) -> List[str]:
        """
        Extrai tokens relevantes de texto livre (conteúdo de página).
        Tokeniza por espaço/pontuação, remove stopwords e lixo,
        injeta termos nucleares encontrados como substring.
        """
        base = text.lower()
        parts = re.split(r"[\s\W]+", base)
        parts = [p for p in parts if p.isalpha() and len(p) >= 3]

        extra_terms: List[str] = []
        for p in parts:
            for core in self.domain_core_terms:
                core_l = core.lower()
                if len(core_l) >= 4 and core_l in p and core_l not in extra_terms:
                    extra_terms.append(core_l)

        tokens = parts + extra_terms
        clean: List[str] = []
        seen: set = set()
        for t in tokens:
            if t in _PT_STOPWORDS or t in _URL_LIXO:
                continue
            if t not in seen:
                seen.add(t)
                clean.append(t)

        # limita para não sobrecarregar o matching
        return clean[:200]

    # -------------------------------------------
    # 4) Score final ontológico
    # -------------------------------------------
    def score(self, url: str, anchor_text: str = "", context_text: str = "") -> float:
        """
        Score ∈ [0,1], combinando:
        - similaridade dos termos da URL (+ âncora/contexto, se fornecidos)
          com os labels dos nós                                       [texto-term]
        - distância no grafo até o conjunto de nós de domínio         [distância]
        - centralidade (PageRank) dos nós de termo                    [centralidade]

        anchor_text/context_text são opcionais (default vazio, mantendo
        compatibilidade). Quando fornecidos (pré-classificação via runner.py),
        colocam a ontologia em pé de igualdade com embedding/LLM, que também
        recebem âncora+contexto além da URL — antes a ontologia via só a URL.

        Diferenças em relação a versões anteriores:
        - A distância até o DOMÍNIO é pré-computada (dist_to_domain).
        - Em vez de olhar (domínio, termo) par a par e pegar só o melhor,
          agregamos a contribuição de TODOS os nós de termo relevantes.
        - A componente de distância passa a ter peso maior no score final.
        """
        # precisa ter nós de domínio, grafo não-direcionado, pagerank e distâncias válidas
        if not self.domain_nodes or not self.Gu or not self.pagerank or not self.dist_to_domain:
            return 0.0

        url_terms = self._extract_url_terms(url)

        extra_text = " ".join(t for t in (anchor_text, context_text) if t).strip()
        if extra_text:
            extra_terms = self._extract_text_terms(extra_text)
            url_terms = url_terms + [t for t in extra_terms if t not in url_terms]

        if not url_terms:
            return 0.0

        term_nodes = self._find_term_nodes(url_terms)
        if not term_nodes:
            # Nenhum nó casa bem com os termos da URL
            return 0.0

        alpha = 1.0  # penalização mais agressiva da distância
        max_pr = self._max_pr if self._max_pr > 0 else 1.0

        per_term_scores: List[float] = []

        for t_nid, t_sim in term_nodes.items():
            # distância desse nó de termo até o conjunto de nós de domínio
            dist = self.dist_to_domain.get(t_nid, math.inf)
            if not math.isfinite(dist):
                # nó completamente fora do componente que contém o domínio
                continue

            # componente de distância: edge-based, com decaimento exponencial
            graph_score = math.exp(-float(dist) / alpha)

            # centralidade do nó de termo
            pr_t = self.pagerank.get(t_nid, 0.0) / max_pr

            # Combinação por nó de termo:
            #  - 0.60 distância (quanto mais perto do domínio, maior)
            #  - 0.20 texto-term (similaridade dos tokens da URL com os labels)
            #  - 0.20 centralidade (nós mais centrais têm um pequeno bônus)
            term_score = (
                0.20 * t_sim +
                0.20 * pr_t +
                0.60 * graph_score
            )
            per_term_scores.append(term_score)

        if not per_term_scores:
            return 0.0

        # AGREGA TODOS OS CAMINHOS:
        # média dos scores de TODOS os nós de termo relevantes
        final_score = sum(per_term_scores) / len(per_term_scores)

        # clamp
        if final_score < 0.0:
            final_score = 0.0
        if final_score > 1.0:
            final_score = 1.0

        return float(final_score)

    def score_text(self, text: str) -> float:
        """
        Score ∈ [0,1] baseado no texto extraído de uma página.
        Usa a mesma lógica de grafo do score(url), mas os tokens
        vêm do conteúdo textual em vez da URL.
        """
        if not self.domain_nodes or not self.Gu or not self.pagerank or not self.dist_to_domain:
            return 0.0

        text_terms = self._extract_text_terms(text)
        if not text_terms:
            return 0.0

        term_nodes = self._find_term_nodes(text_terms)
        if not term_nodes:
            return 0.0

        alpha = 1.0
        max_pr = self._max_pr if self._max_pr > 0 else 1.0
        per_term_scores: List[float] = []

        for t_nid, t_sim in term_nodes.items():
            dist = self.dist_to_domain.get(t_nid, math.inf)
            if not math.isfinite(dist):
                continue
            graph_score = math.exp(-float(dist) / alpha)
            pr_t = self.pagerank.get(t_nid, 0.0) / max_pr
            term_score = 0.20 * t_sim + 0.20 * pr_t + 0.60 * graph_score
            per_term_scores.append(term_score)

        if not per_term_scores:
            return 0.0

        final_score = sum(per_term_scores) / len(per_term_scores)
        return float(max(0.0, min(1.0, final_score)))