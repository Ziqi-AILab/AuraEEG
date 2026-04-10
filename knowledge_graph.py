import json
import logging
import re
from collections import Counter
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import pandas as pd

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

from sklearn.feature_extraction.text import HashingVectorizer

logger = logging.getLogger(__name__)

class _FallbackSentenceEncoder:

    def __init__(self, n_features: int = 384):
        self.vectorizer = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
        )

    def encode(self, texts: List[str]) -> np.ndarray:
        matrix = self.vectorizer.transform(texts)
        return matrix.toarray().astype(np.float32)

class ESGKnowledgeGraph:

    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        self.graph = nx.DiGraph()
        self.entity_embeddings: Dict[str, np.ndarray] = {}
        self.relation_embeddings: Dict[str, np.ndarray] = {}

        if SentenceTransformer is not None:
            self.embedding_model = SentenceTransformer(embedding_model)
            logger.info("Using sentence-transformer encoder '%s' for graph embeddings", embedding_model)
        else:
            self.embedding_model = _FallbackSentenceEncoder()
            logger.warning("sentence-transformers is not installed; using HashingVectorizer fallback embeddings.")

        self.entity_types = {
            "COMPANY", "REGULATION", "TECHNOLOGY", "EMISSION", "ENERGY",
            "WATER", "WASTE", "EMPLOYEE", "COMMUNITY", "SHAREHOLDER",
            "BOARD", "EXECUTIVE", "AUDIT", "COMPLIANCE", "METRIC",
            "GOAL", "INITIATIVE", "RISK", "OPPORTUNITY", "PERCENTAGE",
            "MONETARY_AMOUNT", "YEAR", "CONCEPT",
        }

        self.relation_types = {
            "CAUSES", "LEADS_TO", "RESULTS_IN", "IMPROVES", "REDUCES",
            "INCREASES", "AFFECTS", "INFLUENCES", "CORRELATES_WITH",
            "IMPLEMENTS", "MANAGES", "REPORTS", "MEASURES", "TARGETS",
            "MITIGATES", "ADDRESSES", "COMPLIES_WITH", "VIOLATES",
            "HAS_ASPECT", "RELATES_TO",
        }

        self.domain_knowledge = self._init_domain_knowledge()

    def _init_domain_knowledge(self) -> Dict:
        return {
            "environmental_concepts": {
                "EMISSION": ["co2", "greenhouse gas", "carbon footprint", "emissions"],
                "ENERGY": ["renewable energy", "energy consumption", "efficiency"],
                "WATER": ["water usage", "water conservation", "wastewater"],
                "WASTE": ["waste reduction", "recycling", "circular economy"],
                "RISK": ["biodiversity", "ecosystem", "conservation"],
            },
            "social_concepts": {
                "EMPLOYEE": ["labor rights", "employee", "workplace safety", "training"],
                "COMMUNITY": ["community engagement", "local impact", "social investment"],
                "OPPORTUNITY": ["diversity", "inclusion", "equal opportunity"],
            },
            "governance_concepts": {
                "BOARD": ["board independence", "board diversity", "board oversight"],
                "EXECUTIVE": ["executive compensation", "ceo pay", "pay ratio"],
                "COMPLIANCE": ["disclosure", "reporting", "transparency", "anti-corruption"],
                "AUDIT": ["risk assessment", "risk mitigation", "internal controls"],
            },
            "causal_patterns": [
                (r"reduce[ds]?\s+([a-z][a-z\-\_]+)", "REDUCES"),
                (r"increase[ds]?\s+([a-z][a-z\-\_]+)", "INCREASES"),
                (r"improve[ds]?\s+([a-z][a-z\-\_]+)", "IMPROVES"),
                (r"lead[s]?\s+to\s+([a-z][a-z\-\_]+)", "LEADS_TO"),
                (r"result[s]?\s+in\s+([a-z][a-z\-\_]+)", "RESULTS_IN"),
                (r"cause[ds]?\s+([a-z][a-z\-\_]+)", "CAUSES"),
                (r"implement[s]?\s+([a-z][a-z\-\_]+)", "IMPLEMENTS"),
                (r"manage[s]?\s+([a-z][a-z\-\_]+)", "MANAGES"),
            ],
        }

    def extract_entities_from_text(self, text: str) -> List[Tuple[str, str]]:
        entities: List[Tuple[str, str]] = []
        text_lower = text.lower()

        for category, concepts in self.domain_knowledge.items():
            if not category.endswith("_concepts"):
                continue
            for entity_type, keywords in concepts.items():
                for keyword in keywords:
                    if keyword in text_lower:
                        entities.append((keyword, entity_type))

        percentages = re.findall(r"\d+\.?\d*%", text)
        entities.extend((perc, "PERCENTAGE") for perc in percentages)

        amounts = re.findall(r"\$[\d,]+\.?\d*", text)
        entities.extend((amount, "MONETARY_AMOUNT") for amount in amounts)

        years = re.findall(r"\b(?:19|20)\d{2}\b", text)
        entities.extend((year, "YEAR") for year in years)

        seen = set()
        deduped = []
        for entity in entities:
            if entity not in seen:
                deduped.append(entity)
                seen.add(entity)
        return deduped

    def extract_relations_from_text(self, text: str, entities: List[Tuple[str, str]]) -> List[Tuple[str, str, str]]:
        relations: List[Tuple[str, str, str]] = []
        text_lower = text.lower()
        entity_lookup = {entity_text.lower(): f"{entity_text}_{entity_type}" for entity_text, entity_type in entities}

        for pattern, relation_type in self.domain_knowledge["causal_patterns"]:
            for match in re.finditer(pattern, text_lower):
                object_entity = match.group(1).strip().lower()
                if object_entity in entity_lookup:
                    local_context = text_lower[max(0, match.start() - 80):match.end() + 80]
                    subject_id = None
                    for entity_text, entity_id in entity_lookup.items():
                        if entity_text in local_context and entity_text != object_entity:
                            subject_id = entity_id
                            break
                    if subject_id is not None:
                        relations.append((subject_id, relation_type, entity_lookup[object_entity]))

        entity_items = list(entity_lookup.items())
        for i, (ent1_text, ent1_id) in enumerate(entity_items):
            pos1 = text_lower.find(ent1_text)
            if pos1 < 0:
                continue
            for ent2_text, ent2_id in entity_items[i + 1:]:
                pos2 = text_lower.find(ent2_text)
                if pos2 >= 0 and abs(pos1 - pos2) < 120:
                    relations.append((ent1_id, "RELATES_TO", ent2_id))

        deduped = list(dict.fromkeys(relations))
        return deduped

    def build_graph_from_data(self, processed_data: pd.DataFrame):
        logger.info("Building ESG knowledge graph from %d processed samples", len(processed_data))
        self.graph.clear()
        self.entity_embeddings = {}
        self.relation_embeddings = {}

        entity_counter = Counter()
        relation_counter = Counter()

        for _, row in processed_data.iterrows():
            text = str(row["original_text"])
            category = str(row["category"])
            score = float(row["score"])
            company = str(row["company"])
            company_id = f"{company}_COMPANY"

            self.graph.add_node(company_id, text=company, type="COMPANY", category=category)

            entities = self.extract_entities_from_text(text)
            relations = self.extract_relations_from_text(text, entities)

            for entity_text, entity_type in entities:
                entity_id = f"{entity_text}_{entity_type}"
                self.graph.add_node(
                    entity_id,
                    text=entity_text,
                    type=entity_type,
                    category=category,
                )
                entity_counter[entity_id] += 1
                self.graph.add_edge(
                    company_id,
                    entity_id,
                    relation="HAS_ASPECT",
                    weight=max(abs(score), 1e-3),
                )

            for source_id, relation_type, target_id in relations:
                if source_id in self.graph.nodes and target_id in self.graph.nodes:
                    self.graph.add_edge(source_id, target_id, relation=relation_type, weight=1.0)
                    relation_counter[relation_type] += 1

        self._calculate_node_importance()
        self._generate_embeddings()

        logger.info(
            "Knowledge graph built with %d nodes and %d edges",
            self.graph.number_of_nodes(),
            self.graph.number_of_edges(),
        )
        logger.info("Top entities: %s", entity_counter.most_common(10))
        logger.info("Top relations: %s", relation_counter.most_common(10))

    def _calculate_node_importance(self):
        if self.graph.number_of_nodes() == 0:
            return

        pagerank_scores = nx.pagerank(self.graph)
        degree_centrality = nx.degree_centrality(self.graph)
        betweenness_centrality = nx.betweenness_centrality(self.graph)

        for node in self.graph.nodes:
            self.graph.nodes[node]["pagerank"] = pagerank_scores.get(node, 0.0)
            self.graph.nodes[node]["degree_centrality"] = degree_centrality.get(node, 0.0)
            self.graph.nodes[node]["betweenness_centrality"] = betweenness_centrality.get(node, 0.0)
            self.graph.nodes[node]["importance"] = (
                pagerank_scores.get(node, 0.0) * 0.4
                + degree_centrality.get(node, 0.0) * 0.3
                + betweenness_centrality.get(node, 0.0) * 0.3
            )

    def _generate_embeddings(self):
        logger.info("Generating graph embeddings")
        entity_texts = []
        entity_ids = []
        for node_id, node_data in self.graph.nodes(data=True):
            entity_text = f"{node_data.get('text', node_id)} {node_data.get('type', '')}"
            entity_texts.append(entity_text)
            entity_ids.append(node_id)

        if entity_texts:
            embeddings = self.embedding_model.encode(entity_texts)
            for idx, entity_id in enumerate(entity_ids):
                self.entity_embeddings[entity_id] = np.asarray(embeddings[idx], dtype=np.float32)

        relation_texts = sorted(self.relation_types)
        if relation_texts:
            relation_embeddings = self.embedding_model.encode(relation_texts)
            for idx, relation in enumerate(relation_texts):
                self.relation_embeddings[relation] = np.asarray(relation_embeddings[idx], dtype=np.float32)

    def get_related_entities(self, entity: str, top_k: int = 10) -> List[Tuple[str, float]]:
        if entity not in self.entity_embeddings:
            return []

        entity_embedding = self.entity_embeddings[entity]
        similarities = []
        for other_entity, other_embedding in self.entity_embeddings.items():
            if other_entity == entity:
                continue
            denom = np.linalg.norm(entity_embedding) * np.linalg.norm(other_embedding)
            similarity = 0.0 if denom == 0 else float(np.dot(entity_embedding, other_embedding) / denom)
            similarities.append((other_entity, similarity))

        similarities.sort(key=lambda item: item[1], reverse=True)
        return similarities[:top_k]

    def get_causal_paths(self, source: str, target: str, max_length: int = 3) -> List[List[str]]:
        try:
            return list(nx.all_simple_paths(self.graph, source, target, cutoff=max_length))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

    def get_entity_context(self, entity: str) -> Dict:
        if entity not in self.graph.nodes:
            return {}

        node_data = self.graph.nodes[entity]
        neighbors = list(self.graph.neighbors(entity))
        relations = []
        for neighbor in neighbors:
            edge_data = self.graph.edges[entity, neighbor]
            relations.append({
                "target": neighbor,
                "relation": edge_data.get("relation", "UNKNOWN"),
                "weight": edge_data.get("weight", 0.0),
            })

        return {
            "entity": entity,
            "type": node_data.get("type", "UNKNOWN"),
            "importance": node_data.get("importance", 0.0),
            "neighbors": neighbors,
            "relations": relations,
            "pagerank": node_data.get("pagerank", 0.0),
            "degree_centrality": node_data.get("degree_centrality", 0.0),
        }

    def save_graph(self, filepath: str):
        graph_data = {
            "nodes": {
                node_id: {
                    key: float(value) if isinstance(value, (np.floating, np.float32, np.float64)) else value
                    for key, value in node_data.items()
                }
                for node_id, node_data in self.graph.nodes(data=True)
            },
            "edges": list(self.graph.edges(data=True)),
            "entity_embeddings": {key: value.tolist() for key, value in self.entity_embeddings.items()},
            "relation_embeddings": {key: value.tolist() for key, value in self.relation_embeddings.items()},
        }

        with open(filepath, "w", encoding="utf-8") as handle:
            json.dump(graph_data, handle, indent=2)

    def load_graph(self, filepath: str):
        with open(filepath, "r", encoding="utf-8") as handle:
            graph_data = json.load(handle)

        self.graph = nx.DiGraph()
        for node_id, node_data in graph_data["nodes"].items():
            self.graph.add_node(node_id, **node_data)
        for source, target, edge_data in graph_data["edges"]:
            self.graph.add_edge(source, target, **edge_data)

        self.entity_embeddings = {
            key: np.asarray(value, dtype=np.float32)
            for key, value in graph_data["entity_embeddings"].items()
        }
        self.relation_embeddings = {
            key: np.asarray(value, dtype=np.float32)
            for key, value in graph_data["relation_embeddings"].items()
        }

    def query_knowledge(self, query: str, top_k: int = 5) -> List[Dict]:
        if not self.entity_embeddings:
            return []

        query_embedding = np.asarray(self.embedding_model.encode([query])[0], dtype=np.float32)
        query_norm = np.linalg.norm(query_embedding)
        if query_norm == 0:
            return []

        similarities = []
        for entity, embedding in self.entity_embeddings.items():
            denom = query_norm * np.linalg.norm(embedding)
            similarity = 0.0 if denom == 0 else float(np.dot(query_embedding, embedding) / denom)
            similarities.append((entity, similarity))

        similarities.sort(key=lambda item: item[1], reverse=True)

        results = []
        for entity, similarity in similarities[:top_k]:
            context = self.get_entity_context(entity)
            context["similarity"] = similarity
            results.append(context)
        return results

    def get_statistics(self) -> Dict[str, float]:
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "entities_with_embeddings": len(self.entity_embeddings),
            "relations_with_embeddings": len(self.relation_embeddings),
        }
