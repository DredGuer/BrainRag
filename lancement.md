# 🚀 Guide de Lancement - Multi-RAG Obsidian

> **Système de mémoire cognitive modulaire pour LLM local**
> Version MVP v0.1 - Fonctionnel avec embeddings via Ollama

---

## 📋 État du Projet

**Phase actuelle : MVP v0.1 - Fonctionnel** ✅

| Phase | Statut | Description |
|-------|--------|-------------|
| Phase 1 | ✅ Terminée | Fondations (Qdrant, Indexation) |
| Phase 2 | ✅ Terminée | Multi-RAG + Fusion RRF |
| Phase 3 | ✅ Terminée | Graphe de connaissances |
| Phase 4 | ✅ Terminée | API FastAPI + Query basique |
| Phase 5 | ⏳ | Boucle de réflexion |
| Phase 6 | ⏳ | Mémoire cognitive |
| Phase 7 | ⏳ | Contradiction Engine |
| Phase 8 | ⏳ | Production |

---

## 📁 Structure Actuelle

### Modules Implémentés ✅

| Module | Fichier | Statut |
|--------|---------|--------|
| **API** | `app/main.py` | ✅ FastAPI avec endpoints |
| **API Routes** | `app/api/routes_query.py` | ✅ /query, /health, /rags |
| **Config** | `app/core/config.py` | ✅ Pydantic + YAML |
| **Logging** | `app/core/logging.py` | ✅ structlog |
| **Qdrant Client** | `app/db/qdrant.py` | ✅ Singleton |
| **Indexer** | `app/indexing/indexer.py` | ✅ Avec Ollama Embedder |
| **Ollama Embedder** | `app/indexing/ollama_embedder.py` | ✅ Nouveau |
| **Markdown Parser** | `app/indexing/markdown_parser.py` | ✅ Corrigé |
| **Chunker** | `app/indexing/chunker.py` | ✅ Fonctionnel |
| **RAG Selector** | `app/retrieval/rag_selector.py` | ✅ Fonctionnel |
| **Vector Retriever** | `app/retrieval/vector_retriever.py` | ✅ Fonctionnel |
| **Hybrid Retriever** | `app/retrieval/hybrid_retriever.py` | ✅ Fonctionnel |
| **Reranker** | `app/retrieval/reranker.py` | ✅ Fonctionnel |
| **Fusion RRF** | `app/retrieval/fusion.py` | ✅ Fonctionnel |
| **Ollama Client** | `app/llm/ollama_client.py` | ✅ Fonctionnel |
| **Graphe** | `app/obsidian/graph.py` | ✅ Fonctionnel |

### Modules à Implémenter ⏳

| Module | Fichier | Priorité |
|--------|---------|----------|
| Query Analyzer | `app/reasoning/query_analyzer.py` | Haute |
| Reflection Loop | `app/reasoning/reflection_loop.py` | Haute |
| Contradiction Checker | `app/reasoning/contradiction_checker.py` | Moyenne |
| Memory Writer | `app/memory/memory_writer.py` | Moyenne |
| Session Memory | `app/memory/session_memory.py` | Basse |
| CLI | `cli/main.py` | Moyenne |

---

## 🚀 Lancement du Système

### ⚡ Méthode 1 : Script Bash (Recommandé)

```bash
# 1. Démarrez Ollama (dans un terminal séparé)
ollama serve

# 2. Lancez le système
./run.sh
```

Le script `run.sh` effectue automatiquement :
- ✅ Création du virtual environment (`.venv`)
- ✅ Installation des dépendances Python
- ✅ Démarrage de Qdrant via Docker
- ✅ Configuration des collections Qdrant
- ✅ Indexation du vault
- ✅ Lancement de l'API FastAPI sur `http://localhost:8000`

---

### ⚡ Méthode 2 : Lancement Manuel

```bash
# 1. Activer le virtual environment
source .venv/bin/activate

# 2. Démarrer Qdrant (dans un autre terminal)
docker run -d -p 6333:6333 -v "$(pwd)/data/qdrant:/qdrant/storage" qdrant/qdrant

# 3. Configurer les collections Qdrant
PYTHONPATH=. python scripts/setup_qdrant.py

# 4. Indexer le vault
PYTHONPATH=. python scripts/index_obsidian.py ./vault_example

# 5. Lancer l'API
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

---

### ⚡ Méthode 3 : Python pur

```bash
python start.py
```

> ⚠️ **Note** : Assurez-vous que Docker et Ollama sont démarrés avant.

---

## 🎯 Prérequis

### 1. Docker (Obligatoire)
```bash
# Installer Docker Desktop
# https://www.docker.com/products/docker-desktop/

# Vérifier
 docker --version
```

### 2. Python 3.11+ (Obligatoire)
```bash
python3 --version  # Doit être >= 3.11
```

### 3. Ollama (Obligatoire pour les embeddings)
```bash
# Installer Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Démarrer le serveur
ollama serve

# Vérifier les modèles installés
ollama list
```

### 4. Modèles Requis

Le système utilise **`YOUR_EMBEDDING_MODEL`** pour les embeddings (ex: 768 dimensions ou 1024 dimensions selon le modèle).

```bash
# Vérifier si le modèle est installé
ollama list

# Si non, l'installer (le téléchargement est automatique au premier usage)
ollama pull YOUR_EMBEDDING_MODEL
```

---

## 📊 Endpoints API Disponibles

| Méthode | Endpoint | Description |
|---------|----------|-------------|
| GET | `/` | Page d'accueil |
| GET | `/health` | État du système |
| GET | `/rags` | Liste des RAGs configurés |
| GET | `/api/health` | État du système (API) |
| GET | `/api/rags` | Liste des RAGs (API) |
| POST | `/api/query` | Poser une question |
| GET | `/docs` | Documentation Swagger |
| GET | `/redoc` | Documentation ReDoc |

---

## 📝 Exemples d'Utilisation

### 1. Tester le health check
```bash
curl http://localhost:8000/health
# ou
curl http://localhost:8000/api/health
```

### 2. Lister les RAGs disponibles
```bash
curl http://localhost:8000/rags
# ou
curl http://localhost:8000/api/rags
```

### 3. Poser une question
```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Quelle est l architecture du système Multi-RAG Obsidian ?",
    "mode": "balanced",
    "bases": ["USER_DATA", "BASE_1", "BASE_2", "BASE_3"]
  }'
```

### 4. Poser une question en mode rapide
```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Test rapide", "mode": "fast"}'
```

---

## 🔧 Configuration

### Modèles d'Embedding

Le système supporte deux backends pour les embeddings :

| Backend | Modèle | Avantage | Inconvénient |
|---------|--------|----------|--------------|
| **Ollama** | `YOUR_EMBEDDING_MODEL` | ✅ Pas de problèmes de cache, facile à configurer | Latence réseau |
| SentenceTransformer | `BAAI/bge-m3` | ✅ Local, rapide | ❌ Problèmes de cache de fichiers |

**Configuration actuelle :** `use_ollama: true` dans `config/settings.yaml`

Pour changer :
```yaml
# Dans config/settings.yaml
embeddings:
  model: "YOUR_EMBEDDING_MODEL"  # Ex: "nomic-embed-text:latest"
  use_ollama: true  # ou false pour SentenceTransformer
```

### Modification du Modèle

Pour utiliser un autre modèle Ollama :
```yaml
# Dans config/settings.yaml
embeddings:
  model: "YOUR_EMBEDDING_MODEL"  # Ex: "nomic-embed-text-v2-moe:latest" (1024d) ou "nomic-embed-text:latest" (768d)
  use_ollama: true
```

Modèles recommandés :
- `nomic-embed-text-v2-moe:latest` (1024d, meilleure qualité)
- `nomic-embed-text:latest` (768d, plus léger)
- `bge-m3` (768d, multilingue)

---

## 🐛 Résolution des Problèmes

### Problème : ModuleNotFoundError

**Erreur :** `ModuleNotFoundError: No module named 'app'`

**Solution :** Utiliser `PYTHONPATH=.` avant la commande
```bash
PYTHONPATH=. python scripts/index_obsidian.py ./vault_example
```

---

### Problème : File name too long

**Erreur :** `[Errno 63] File name too long`

**Solution :** Le problème vient des chemins absolus trop longs sur macOS.
- ✅ Corrigé : Utilisation de chemins relatifs dans `markdown_parser.py`
- ✅ Corrigé : Troncature des textes à 8000 caractères
- ✅ Corrigé : Utilisation d'Ollama au lieu de SentenceTransformer

---

### Problème : Ollama non démarré

**Erreur :** `ConnectionError: Failed to connect to Ollama`

**Solution :**
```bash
# Démarrer Ollama
ollama serve

# Vérifier
curl http://localhost:11434/api/tags
```

---

### Problème : Qdrant non démarré

**Erreur :** `failed to connect to the docker API`

**Solution :**
```bash
# Démarrer Qdrant
docker run -d -p 6333:6333 -v "$(pwd)/data/qdrant:/qdrant/storage" qdrant/qdrant

# Vérifier
curl http://localhost:6333/readyz
```

---

## 📚 Fichiers de Configuration

| Fichier | Rôle |
|---------|------|
| `config/settings.yaml` | Configuration principale |
| `config/rag_config.yaml` | Configuration des bases de connaissances par domaine |
| `config/prompts.yaml` | Prompts pour le LLM |
| `config/scoring.yaml` | Poids et scoring |

---

## 🔄 Mises à Jour Récentes

### Commit : `feat: MVP fonctionnel avec embeddings via Ollama`

**Changements :**
- ✅ Ajout de `app/indexing/ollama_embedder.py` pour utiliser Ollama
- ✅ Modification de `Indexer` pour supporter Ollama ou SentenceTransformer
- ✅ Correction des imports cassés (`prompts.py`, `extract_frontmatter`)
- ✅ Correction des chemins trop longs (chemins relatifs)
- ✅ Correction des erreurs de syntaxe dans `markdown_parser.py`
- ✅ Ajout de `run.sh` et `start.py` pour un lancement simplifié
- ✅ Ajout de `lancement.md` avec la documentation de lancement
- ✅ Mise à jour de `config/settings.yaml` pour utiliser Ollama embeddings
- ✅ Ajout de `app/db/qdrant.py` (client singleton)
- ✅ Ajout de `app/api/routes_query.py` (endpoints /query, /health, /rags)
- ✅ Phase 4 terminée: API FastAPI + Query basique avec bases de connaissances génériques

---

## 🎉 Prochaines Étapes

1. **Tester le MVP** avec `./run.sh`
2. **Poser des questions** via l'API `/api/query`
3. **Indexer vos propres notes** dans `vault_example/` en créant des dossiers BASE_1, BASE_2, etc.
4. **Implémenter la boucle de réflexion** (Phase 5)
5. **Ajouter la mémoire cognitive** (Phase 6)
6. **Implémenter le Contradiction Engine** (Phase 7)

---

## 📞 Support

Pour les questions ou problèmes :
- Vérifiez les logs dans le terminal
- Consultez `lancement.md` pour les instructions détaillées
- Vérifiez que Docker, Ollama et Qdrant sont démarrés

---

*Documentation générée pour Multi-RAG Obsidian - MVP v0.1*
*Dernière mise à jour : 2025-05-10*
