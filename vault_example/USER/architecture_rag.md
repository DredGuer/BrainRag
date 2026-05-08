---
type: concept
domain: USER
status: canonical
importance_score: 0.9
trust_score: 0.9
recency_score: 0.9
usage_frequency: 50
tags: [architecture, RAG, système]
created: 2025-01-02T00:00:00
title: Architecture RAG Personnel
---

# Architecture RAG Personnel

## Principes de base

Mon approche RAG repose sur plusieurs piliers:

1. **Multi-RAG par domaine**: Chaque domaine de connaissance a sa propre collection Qdrant
2. **RAG_USER obligatoire**: Ma mémoire personnelle est TOUJOURS incluse avec un poids x2
3. **Exploration de graphe**: Les [[wikilinks]] Obsidian sont explorés pour enrichir le contexte
4. **Recherche hybride**: Combinaison de vectoriel (Qdrant) et lexicale (BM25)

## Domaines définis

- **USER**: Mémoire personnelle (poids=2.0, trust=0.9)
- **IA**: Connaissances techniques IA/LLM (poids=1.0, trust=0.8)
- **PULMIND**: Projet [[PulMind]] (poids=1.0, trust=0.85)
- **NVNC**: Lore et univers [[NVNC]] (poids=1.2, trust=0.95)
- **META**: Raisonnements passés (poids=0.7, trust=0.75)

## Pipeline de réponse

1. **Réception de la question**
2. **Analyse d'intention** → Génération de JSON avec intent, domaines, axes
3. **Sélection hiérarchique des RAGs** (USER toujours inclus)
4. **Génération d'axes de recherche** via LLM
5. **Récupération hybride par axe** (vectorielle + BM25)
6. **Exploration graphe Obsidian** (BFS sur wikilinks, max_depth=2)
7. **Reranking composite** (score = vectoriel*0.35 + bm25*0.15 + graphe*0.15 + rag*0.15 + importance*0.10 + récence*0.05 + feedback*0.05)
8. **Détection des contradictions** (LLM → arbitrage par trust_score)
9. **Synthèse finale** (LLM avec contexte filtré)
10. **Sauvegarde dans USER/auto-generated/** (note Markdown avec frontmatter YAML)

## Modes de profondeur

| Mode | Réflexion | Graph Depth | Top K | Contradiction Check |
|------|-----------|-------------|-------|---------------------|
| fast | ❌ | 0 | 6 | ❌ |
| balanced | ✅ | 1 | 10 | ❌ |
| deep | ✅ | 2 | 16 | ✅ |

## Fusion RRF

Utilisation de Reciprocal Rank Fusion pour fusionner les résultats de plusieurs RAGs.
Chaque RAG a un poids de base, mais la fusion se fait par position dans les résultats.

Formule RRF: score = 1 / (k + rank)
Où k est un paramètre (typiquement 60)

## Gestion des contradictions

Lorsque des sources contradictionnelles sont détectées:
1. Identifier les deux sources
2. Comparer leurs trust_scores
3. Arbitrer en faveur de la source avec le trust_score le plus élevé
4. Exposer les deux versions si trust_scores égaux

Voir aussi: [[Contradiction Engine]]
