---
type: concept
domain: USER_DATA
status: canonical
importance_score: 0.9
trust_score: 0.9
recency_score: 0.9
usage_frequency: 50
tags: [architecture, RAG, system]
created: 2025-01-02T00:00:00
title: Personal RAG Architecture
---

# Personal RAG Architecture

## Basic Principles

This RAG approach is based on several pillars:

1. **Multi-RAG per domain**: Each knowledge domain has its own Qdrant collection
2. **USER_DATA mandatory**: Personal memory is ALWAYS included with weight x2.0
3. **Graph exploration**: Obsidian [[wikilinks]] are explored to enrich context
4. **Hybrid search**: Combination of vector (Qdrant) and lexical (BM25)

## Defined Bases

Replace these with your own knowledge bases:

- **USER_DATA**: Personal memory (weight=2.0, trust=0.9) - ALWAYS included
- **BASE_1**: Technical knowledge (weight=1.2, trust=0.95)
- **BASE_2**: Projects and specifications (weight=1.0, trust=0.85)
- **BASE_3**: Resources and tutorials (weight=1.0, trust=0.8)
- **BASE_4**: System metadata (weight=0.7, trust=0.75)

## Response Pipeline

1. **Receive question**
2. **Intent analysis** → Generate JSON with intent, bases, axes
3. **Hierarchical base selection** (USER_DATA always included)
4. **Generate research axes** via LLM
5. **Hybrid retrieval per axis** (vector + BM25)
6. **Obsidian graph exploration** (BFS on wikilinks, max_depth=2)
7. **Composite reranking** (score = vector*0.35 + bm25*0.15 + graph*0.15 + base*0.15 + importance*0.10 + recency*0.05 + feedback*0.05)
8. **Contradiction detection** (LLM → arbitration by trust_score)
9. **Final synthesis** (LLM with filtered context)
10. **Save in USER_DATA/auto-generated/** (Markdown note with YAML frontmatter)

## Depth Modes

| Mode | Reflection | Graph Depth | Top K | Contradiction Check |
|------|-----------|-------------|-------|---------------------|
| fast | ❌ | 0 | 6 | ❌ |
| balanced | ✅ | 1 | 10 | ❌ |
| deep | ✅ | 2 | 16 | ✅ |

## RRF Fusion

Use of Reciprocal Rank Fusion to merge results from multiple bases.
Each base has a base weight, but fusion is done by position in results.

RRF formula: score = 1 / (k + rank)
Where k is a parameter (typically 60)

## Contradiction Management

When contradictory sources are detected:
1. Identify both sources
2. Compare their trust_scores
3. Arbitrate in favor of the source with the highest trust_score
4. Expose both versions if trust_scores are equal

See also: [[Contradiction Engine]]

---
*Personal RAG architecture template - Customize with your own bases*
