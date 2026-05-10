# Multi-RAG Obsidian

> **Système de Mémoire Cognitive Modulaire pour LLM Local**
> Architecture RAG avancée avec Boucle de Réflexion, Graphe Obsidian et Contradiction Engine

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green.svg)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-vectorDB-orange.svg)](https://qdrant.tech/)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](https://www.gnu.org/licenses/agpl-3.0.html)

---

## Aperçu

**Multi-RAG Obsidian** transforme un vault Obsidian en **mémoire cognitive active** pour un LLM local.

Le projet ne se limite pas à faire de la recherche documentaire. Il vise à créer un système de raisonnement augmenté, capable de :

- récupérer des informations depuis plusieurs bases de connaissances spécialisées ;
- toujours intégrer le contexte utilisateur (RAG_USER obligatoire) ;
- explorer les liens Obsidian comme un graphe de pensée ;
- filtrer, classer et synthétiser les informations ;
- détecter les contradictions entre sources ;
- produire des réponses personnalisées, sourcées et évolutives ;
- sauvegarder automatiquement les raisonnements dans Obsidian.

### Pipeline de traitement

```
Question classique :   Question → Recherche → Réponse

Multi-RAG Obsidian :   Question
                       → analyse de l'intention
                       → sélection des mémoires pertinentes
                       → exploration du graphe Obsidian
                       → recherche vectorielle hybride
                       → reranking + pruning
                       → vérification des contradictions
                       → synthèse personnalisée
                       → sauvegarde dans la mémoire utilisateur
```

---

## Fonctionnalités Clés

| Fonctionnalité | Description |
|---|---|
| **Multi-RAG par domaine** | Chaque domaine a son propre espace vectoriel Qdrant |
| **RAG_USER obligatoire** | Le contexte utilisateur est systématiquement inclus |
| **Boucle de réflexion** | Génération d'axes → Exploration graphe → Fusion → Synthèse |
| **Graphe Obsidian** | Exploration BFS des wikilinks avec profondeur contrôlée |
| **Recherche hybride** | Vectorielle + BM25 + graphe |
| **Reranking pondéré** | Score composite multi-critères |
| **Contradiction Engine** | Détection et arbitrage des conflits entre sources |
| **Indexation automatique** | Watcher watchdog en temps réel |
| **Mémoire cognitive** | Working, Session, User, Semantic, Episodic, Meta, Archived |
| **Notes auto** | Sauvegarde structurée dans `USER/auto-generated/` |

---

## Architecture Générale

```
                 ┌─────────────────────┐
                 │     Obsidian Vault   │
                 │  Markdown + Wikilinks│
                 └──────────┬──────────┘
                            │
                            ▼
                  ┌──────────────────┐
                  │  Watcher Indexer │
                  │     watchdog     │
                  └────────┬─────────┘
                           │
                           ▼
              ┌──────────────────────────┐
              │  Parser Markdown/YAML    │
              │  chunks + metadata       │
              └───────────┬──────────────┘
                          │
                          ▼
              ┌──────────────────────────┐
              │ Embedding Model          │
              │ bge-m3 / e5 / MiniLM     │
              └───────────┬──────────────┘
                          │
                          ▼
              ┌──────────────────────────┐
              │ Qdrant Vector Store      │
              │ collections par RAG      │
              └───────────┬──────────────┘
                          │
                          ▼
┌──────────────────────────────────────────────────────┐
│                  FastAPI Backend                     │
│  Query Analyzer → RAG Selector → Graph Explorer     │
│  Hybrid Retriever → Reranker → Contradiction Engine │
│  LLM Synthesizer → Memory Writer                    │
└──────────────────────────────────────────────────────┘
                          │
                          ▼
              ┌──────────────────────────┐
              │ Ollama / Mistral / LLM   │
              └──────────────────────────┘
```

---

## Stack Technique

| Composant | Technologie |
|---|---|
| **LLM** | Ollama — mistral / mistral-nemo / llama3.1 / qwen2.5 |
| **Vector DB** | Qdrant |
| **Embeddings** | sentence-transformers — bge-m3 (recommandé) |
| **Backend API** | FastAPI + Uvicorn |
| **CLI** | Typer |
| **Graphe** | NetworkX |
| **Watcher** | watchdog |
| **Config** | Pydantic + YAML |
| **Logging** | structlog |
| **DB locale** | SQLite (logs, feedback, sessions) |
| **Cache** | Redis (optionnel) |

### Modèles recommandés

**Embeddings (via Ollama - recommandé) :**
```
nomic-embed-text-v2-moe:latest         → Recommandé (1024d, meilleure qualité, français natif)
nomic-embed-text:latest                → Bon compromis (768d, plus léger)
```

**Embeddings (via SentenceTransformers - alternative) :**
```
bge-m3                                  → Alternative (768d, multilingue)
multilingual-e5-large                   → Bon compromis
paraphrase-multilingual-mpnet-base-v2  → Alternative
all-MiniLM-L6-v2                       → Prototype léger uniquement
```

**LLM local via Ollama :**
```
mistral:7b / qwen2.5:7b     → Réflexion légère, analyse d'intention
llama3.1:8b / mistral-nemo  → Synthèse poussée
qwen2.5:14b                 → Production optimale
```

> **✨ Configuration actuelle :** Le système utilise `nomic-embed-text-v2-moe:latest` via Ollama pour éviter les problèmes de cache de fichiers.

---

## Structure du Projet

```
multi-rag-obsidian/
│
├── README.md
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── .env.example
│
├── config/
│   ├── settings.yaml
│   ├── rag_config.yaml
│   ├── prompts.yaml
│   └── scoring.yaml
│
├── app/
│   ├── main.py
│   ├── api/
│   │   ├── routes_query.py
│   │   ├── routes_index.py
│   │   ├── routes_feedback.py
│   │   └── routes_health.py
│   ├── core/
│   │   ├── config.py
│   │   ├── logging.py
│   │   └── security.py
│   ├── indexing/
│   │   ├── watcher.py
│   │   ├── markdown_parser.py
│   │   ├── chunker.py
│   │   ├── frontmatter.py
│   │   └── indexer.py
│   ├── retrieval/
│   │   ├── rag_selector.py
│   │   ├── vector_retriever.py
│   │   ├── bm25_retriever.py
│   │   ├── graph_retriever.py
│   │   ├── hybrid_retriever.py
│   │   ├── reranker.py
│   │   └── fusion.py
│   ├── reasoning/
│   │   ├── query_analyzer.py
│   │   ├── reflection_loop.py
│   │   ├── contradiction_checker.py
│   │   ├── confidence.py
│   │   └── synthesizer.py
│   ├── memory/
│   │   ├── user_memory.py
│   │   ├── meta_memory.py
│   │   ├── session_memory.py
│   │   └── memory_writer.py
│   ├── obsidian/
│   │   ├── vault.py
│   │   ├── wikilinks.py
│   │   ├── graph.py
│   │   └── note_creator.py
│   ├── llm/
│   │   ├── ollama_client.py
│   │   └── prompts.py
│   └── db/
│       ├── qdrant.py
│       ├── sqlite.py
│       └── cache.py
│
├── cli/
│   └── main.py
├── scripts/
│   ├── setup_qdrant.py
│   ├── index_obsidian.py
│   └── create_sample_notes.py
├── tests/
│   ├── test_indexing.py
│   ├── test_retrieval.py
│   ├── test_graph.py
│   ├── test_query.py
│   ├── test_llm.py
│   ├── test_rag.py
│   ├── test_obsidian.py
│   └── test_reflection.py
└── vault_example/
    ├── USER/
    │   └── auto-generated/
    ├── IA/
    ├── PulMind/
    └── NVNC/
```

---

## Configuration

### `config/settings.yaml`

```yaml
app:
  name: "Multi-RAG Obsidian"
  environment: "local"
  debug: true

vault:
  path: "./vault"
  auto_generated_path: "./vault/USER/auto-generated"
  supported_extensions: [".md"]

qdrant:
  host: "localhost"
  port: 6333
  storage_path: "./data/qdrant"

ollama:
  host: "http://localhost:11434"
  default_model: "mistral"
  reflection_model: "mistral"
  synthesis_model: "mistral-nemo"

embeddings:
  model: "BAAI/bge-m3"
  batch_size: 32
  cache_size: 2000

chunking:
  chunk_size: 800
  chunk_overlap: 120

retrieval:
  top_k_per_rag: 8
  final_top_k: 12
  use_bm25: true
  use_vector: true
  use_graph: true
  use_reranker: true

graph:
  max_depth: 2
  max_nodes: 25

reflection:
  enabled: true
  max_axes: 4
  contradiction_check: true
  auto_save_answer: true

memory:
  session_enabled: true
  auto_generate_notes: true
  deduplicate_questions: true

modes:
  fast:
    reflection: false
    graph_depth: 0
    top_k: 6
  balanced:
    reflection: true
    graph_depth: 1
    top_k: 10
  deep:
    reflection: true
    graph_depth: 2
    contradiction_check: true
    top_k: 16
```

### `config/rag_config.yaml`

```yaml
rags:
  USER:
    path: "vault/USER"
    collection: "rag_user"
    required: true
    base_weight: 2.0
    trust_score: 0.9
    description: "Mémoire personnelle utilisateur"
  IA:
    path: "vault/IA"
    collection: "rag_ia"
    required: false
    base_weight: 1.0
    trust_score: 0.8
    description: "Connaissances IA, LLM, agents"
  PULMIND:
    path: "vault/PulMind"
    collection: "rag_pulmind"
    required: false
    base_weight: 1.0
    trust_score: 0.85
    description: "Mémoire liée au projet PulMind"
  NVNC:
    path: "vault/NVNC"
    collection: "rag_nvnc"
    required: false
    base_weight: 1.2
    trust_score: 0.95
    description: "Lore, univers et concepts NVNC"
  META:
    path: "vault/USER/meta"
    collection: "rag_meta"
    required: false
    base_weight: 0.7
    trust_score: 0.75
    description: "Raisonnements précédents, erreurs, synthèses"

domain_rags:
  IA: ["USER", "IA"]
  PulMind: ["USER", "PulMind", "IA"]
  NVNC: ["USER", "NVNC", "IA"]
  default: ["USER", "IA", "PulMind", "NVNC"]
```

---

## Pipeline de Réponse Détaillé

### Étape 1 — Analyse d'intention

```json
{
  "intent": "architecture_design",
  "domains": ["PULMIND", "NVNC", "USER", "IA"],
  "requires_user_context": true,
  "requires_graph_exploration": true,
  "requires_contradiction_check": true,
  "complexity": "high"
}
```

### Étape 2 — Sélection hiérarchique des RAGs

```
RAG_USER      → obligatoire (weight: 2.0)
RAG_PULMIND   → prioritaire
RAG_NVNC      → secondaire
RAG_IA        → support technique
RAG_META      → si raisonnement similaire existant
```

### Étape 3 — Génération d'axes de recherche (LLM)

```json
{
  "axes": [
    { "name": "Mémoire utilisateur", "keywords": ["RAG_USER", "personnalisation"], "rags": ["USER", "PULMIND"] },
    { "name": "Isolation des domaines", "keywords": ["namespace", "contamination"], "rags": ["IA", "NVNC"] },
    { "name": "Architecture cognitive", "keywords": ["mémoire active", "meta-rag"], "rags": ["USER", "META"] }
  ]
}
```

### Étape 4 — Récupération hybride

Chaque axe déclenche en parallèle : recherche vectorielle + BM25 + exploration graphe BFS.

### Étape 5 — Reranking composite

```
score_final =
  score_vectoriel  * 0.35
+ score_bm25       * 0.15
+ score_graphe     * 0.15
+ score_rag        * 0.15
+ score_importance * 0.10
+ score_recence    * 0.05
+ score_feedback   * 0.05
```

### Étape 6 — Contradiction Engine

```
Source A (RAG_NVNC, trust=0.95) : statut canonique
Source B (RAG_USER, trust=0.90) : statut expérimental (plus récent)
→ Arbitrage : exposer les deux versions avec explication
```

### Étape 7 — Synthèse et sauvegarde

Réponse sauvegardée dans `USER/auto-generated/` :

```yaml
---
type: rag_answer
auto: true
created: 2025-01-01
question_hash: "a92fd1"
rags_used: [USER, PULMIND, NVNC]
confidence: 0.82
feedback: null
---
```

---

## Système de Mémoire Cognitive

| Type | Rôle |
|---|---|
| Working Memory | Contexte immédiat de la conversation |
| Session Memory | Mémoire temporaire de la session |
| User Memory | Préférences et historique utilisateur |
| Semantic Memory | Connaissances stables par domaine |
| Episodic Memory | Événements et interactions passées |
| Meta Memory | Raisonnements, erreurs, corrections |
| Archived Memory | Anciennes notes compressées |

### Frontmatter recommandé

```yaml
---
type: concept
domain: NVNC
status: canonical
importance_score: 0.8
trust_score: 0.95
recency_score: 0.6
usage_frequency: 12
contradiction_score: 0.1
last_indexed: 2025-01-01
---
```

---

## Installation

```bash
git clone https://github.com/nvnc/multi-rag-obsidian.git
cd multi-rag-obsidian
pip install -r requirements.txt
cp .env.example .env
docker run -p 6333:6333 -v $(pwd)/data/qdrant:/qdrant/storage qdrant/qdrant
python scripts/setup_qdrant.py
python scripts/index_obsidian.py
uvicorn app.main:app --reload
```

---

## Utilisation CLI

```bash
python -m app.main chat
python -m app.main query "Question"
python -m app.main query --mode deep "Question complexe"
python -m app.main index rebuild
python -m app.main graph stats
python -m app.main feedback a92fd1 up
```

## API REST — Endpoints Principaux

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/health` | État du système |
| POST | `/query` | Requête complète avec réflexion |
| POST | `/rags/search` | Recherche directe dans les RAGs |
| GET | `/graph/explore` | Explorer les wikilinks |
| POST | `/index/rebuild` | Réindexer le vault |
| POST | `/feedback` | Envoyer un feedback |

---

## Docker Compose

```yaml
version: "3.9"
services:
  qdrant:
    image: qdrant/qdrant:latest
    ports: ["6333:6333"]
    volumes: ["./data/qdrant:/qdrant/storage"]
  api:
    build: .
    ports: ["8000:8000"]
    volumes: ["./vault:/app/vault", "./config:/app/config"]
    environment: ["OLLAMA_HOST=http://host.docker.internal:11434"]
    depends_on: [qdrant]
```

---

## Risques et Mitigations

| Risque | Mitigation |
|---|---|
| Trop de contexte | Retrieval → Ranking → Pruning → Contradiction → Synthesis |
| Latence excessive | Cache Redis, modes fast/balanced/deep, modèles spécialisés |
| Surpondération RAG_USER | Poids dynamique, scoring de fraîcheur |
| Dérive sémantique | Hash + date de modif → réindexation incrémentale |
| Contamination sémantique | Collections Qdrant strictement isolées |

---

## Roadmap

| Version | Objectif |
|---|---|
| v0.1 | MVP — Indexation + Query + RAG_USER |
| v0.2 | Multi-RAG propre + Fusion RRF + CLI |
| v0.3 | Graphe Obsidian + BFS |
| v0.4 | Boucle de réflexion + sauvegarde auto |
| v0.5 | Mémoire cognitive + feedback |
| v0.6 | Contradiction Engine |
| v1.0 | Assistant stable + tests + docs |
| v1.1+ | Interface web, multi-utilisateurs, plugin Obsidian |

---

## Licence

**GNU Affero General Public License v3.0 (AGPL-3.0)**

Copyright (C) 2025 Adrien Nault <contact@nvnc.fr>

Ce projet est distribué sous la licence **AGPL-3.0**, une licence copyleft forte qui garantit :
- La liberté d'utiliser, modifier et distribuer le logiciel
- L'obligation de partager le code source des versions modifiées
- La protection contre l'appropriation privée (trou de la licence AGPL)

Pour plus de détails, consulter : [Licence AGPL-3.0 complète](https://www.gnu.org/licenses/agpl-3.0.html)

**Email** : contact@nvnc.fr | **GitHub** : https://github.com/nvnc/multi-rag-obsidian

---

## Conditions d'utilisation supplémentaires

> ⚠️ **Restriction commerciale**

Toute utilisation commerciale de ce logiciel générant un **chiffre d'affaires annuel supérieur à 50 000€** doit faire l'objet d'un **accord écrit préalable** avec l'auteur.

**Contact** : Adrien Nault — contact@nvnc.fr

Cette restriction s'ajoute aux obligations de la licence AGPL-3.0 et ne limite pas les usages personnels, éducatifs ou les utilisations commerciales à faible volume.
