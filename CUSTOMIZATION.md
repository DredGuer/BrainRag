# 🎨 Guide de Personnalisation - Multi-RAG Obsidian

> **Comment adapter ce système à vos propres besoins**

Ce guide vous explique étape par étape comment personnaliser Multi-RAG Obsidian avec vos propres bases de connaissances, modèles LLM et configuration.

---

## 📚 Table des Matières

1. [Structure des Bases de Connaissances](#1-structure-des-bases-de-connaissances)
2. [Configuration de Base](#2-configuration-de-base)
3. [Personnalisation des Bases](#3-personnalisation-des-bases)
4. [Configuration des Modèles LLM](#4-configuration-des-modles-llm)
5. [Configuration des Embeddings](#5-configuration-des-embeddings)
6. [Ajout de Nouvelles Bases](#6-ajout-de-nouvelles-bases)
7. [Personnalisation des Poids et Scores](#7-personnalisation-des-poids-et-scores)
8. [Création de Modes Personnalisés](#8-création-de-modes-personnalisés)
9. [Structuration de vos Notes Obsidian](#9-structuration-de-vos-notes-obsidian)
10. [Indexation et Test](#10-indexation-et-test)

---

## 1. Structure des Bases de Connaissances

Le système utilise par défaut **5 bases de connaissances** :

| Base | Dossier | Collection Qdrant | Rôle | Poids | Confiance |
|------|---------|-------------------|------|-------|-----------|
| **USER_DATA** | `vault_example/USER_DATA/` | `rag_user_data` | Mémoire personnelle (TOUJOURS incluse) | 2.0 | 0.9 |
| **BASE_1** | `vault_example/BASE_1/` | `rag_base_1` | Base principale (ex: documentation) | 1.2 | 0.95 |
| **BASE_2** | `vault_example/BASE_2/` | `rag_base_2` | Projets spécifiques | 1.0 | 0.85 |
| **BASE_3** | `vault_example/BASE_3/` | `rag_base_3` | Ressources techniques | 1.0 | 0.8 |
| **BASE_4** | `vault_example/USER_DATA/meta/` | `rag_meta` | Métadonnées système | 0.7 | 0.75 |

> ⚠️ **Important** : USER_DATA est **TOUJOURS incluse** dans chaque requête pour personnaliser les réponses.

---

## 2. Configuration de Base

### Fichiers Principaux

```
multi-rag-obsidian/
├── config/
│   ├── settings.yaml          # Configuration globale
│   └── rag_config.yaml        # Configuration des bases
├── vault_example/
│   ├── USER_DATA/             # Vos notes personnelles
│   │   ├── auto-generated/    # Notes générées automatiquement
│   │   └── ...                # Vos fichiers .md
│   ├── BASE_1/               # Base 1
│   │   └── ...               # Vos fichiers .md
│   ├── BASE_2/               # Base 2
│   │   └── ...               # Vos fichiers .md
│   └── BASE_3/               # Base 3
│       └── ...               # Vos fichiers .md
└── scripts/
    ├── setup_qdrant.py        # Configuration Qdrant
    └── index_obsidian.py      # Indexation du vault
```

---

## 3. Personnalisation des Bases

### Étape 1 : Renommer les dossiers

```bash
# Exemple : renommer BASE_1 en "Technical_Docs"
cd vault_example
mv BASE_1 Technical_Docs
```

### Étape 2 : Mettre à jour `config/rag_config.yaml`

```yaml
rags:
  USER_DATA:
    path: "vault_example/USER_DATA"
    collection: "rag_user_data"
    required: true
    base_weight: 2.0
    trust_score: 0.9
    description: "Ma mémoire personnelle"
    color: "#4CAF50"
    icon: "👤"
  
  Technical_Docs:  # Anciennement BASE_1
    path: "vault_example/Technical_Docs"
    collection: "rag_technical_docs"
    required: false
    base_weight: 1.2
    trust_score: 0.95
    description: "Documentation technique"
    color: "#FF5722"
    icon: "📚"
  
  My_Projects:  # Anciennement BASE_2
    path: "vault_example/My_Projects"
    collection: "rag_my_projects"
    required: false
    base_weight: 1.0
    trust_score: 0.85
    description: "Mes projets personnels"
    color: "#9C27B0"
    icon: "🗂️"
```

### Étape 3 : Mettre à jour les mappings

```yaml
# Mapping des domaines vers les bases
domain_rags:
  technical: ["USER_DATA", "Technical_Docs"]
  projects: ["USER_DATA", "My_Projects", "Technical_Docs"]
  default: ["USER_DATA", "Technical_Docs", "My_Projects"]

# Priorités de sélection
selection_priority:
  - Technical_Docs
  - My_Projects
```

---

## 4. Configuration des Modèles LLM

### Dans `config/settings.yaml`

```yaml
ollama:
  host: "http://localhost:11434"
  default_model: "YOUR_PREFERRED_MODEL"    # Modèle principal
  reflection_model: "YOUR_PREFERRED_MODEL"  # Pour l'analyse
  synthesis_model: "YOUR_PREFERRED_MODEL"   # Pour la génération
  timeout: 120
```

### Modèles Recommandés

| Usage | Modèle | Taille | Mémoire requise |
|-------|--------|-------|----------------|
| Analyse | mistral:7b | 7B | 8-16 GB |
| Analyse | qwen2.5:7b | 7B | 8-16 GB |
| Synthèse | llama3.1:8b | 8B | 16-24 GB |
| Synthèse | mistral-nemo:12b | 12B | 24-32 GB |
| Production | qwen2.5:14b | 14B | 32-40 GB |
| Production | llama3.1:70b | 70B | 80+ GB |

### Installation d'un modèle

```bash
# Lister les modèles disponibles
ollama list

# Télécharger un nouveau modèle
ollama pull mistral:7b

# Démarrer le serveur Ollama
ollama serve
```

---

## 5. Configuration des Embeddings

### Deux options disponibles

#### Option A : Ollama (Recommandé - pas de problèmes de cache)

```yaml
# Dans config/settings.yaml
embeddings:
  model: "YOUR_EMBEDDING_MODEL"  # Ex: nomic-embed-text:latest
  use_ollama: true
  batch_size: 32
  cache_size: 2000
```

Modèles d'embedding recommandés pour Ollama :
- `nomic-embed-text:latest` (768 dimensions) - Bon compromis
- `nomic-embed-text-v2-moe:latest` (1024 dimensions) - Meilleure qualité

#### Option B : SentenceTransformers (Local)

```yaml
embeddings:
  model: "BAAI/bge-m3"  # Ou autre modèle SentenceTransformer
  use_ollama: false
  batch_size: 32
  cache_size: 2000
```

> ⚠️ **Attention** : Certains modèles SentenceTransformer peuvent avoir des problèmes de cache sur macOS.

---

## 6. Ajout de Nouvelles Bases

### Étape 1 : Créer le dossier

```bash
mkdir -p vault_example/MY_NEW_BASE
```

### Étape 2 : Ajouter des notes Markdown

```bash
# Créer un fichier exemple
echo "# Ma nouvelle base de connaissances" > vault_example/MY_NEW_BASE/knowledge.md
```

### Étape 3 : Configurer dans `rag_config.yaml`

```yaml
rags:
  MY_NEW_BASE:
    path: "vault_example/MY_NEW_BASE"
    collection: "rag_my_new_base"
    required: false
    base_weight: 1.0
    trust_score: 0.8
    description: "Description de ma nouvelle base"
    color: "#FF9800"
    icon: "💡"
```

### Étape 4 : Mettre à jour le mapping

```yaml
domain_rags:
  my_domain: ["USER_DATA", "MY_NEW_BASE"]
  default: ["USER_DATA", "BASE_1", "BASE_2", "BASE_3", "MY_NEW_BASE"]

selection_priority:
  - BASE_1
  - BASE_2
  - MY_NEW_BASE
  - BASE_3
```

### Étape 5 : Reconfigurer Qdrant

```bash
# Supprimer l'ancienne configuration
rm -rf data/qdrant

# Redémarrer Qdrant
docker run -d -p 6333:6333 -v "$(pwd)/data/qdrant:/qdrant/storage" qdrant/qdrant

# Configurer les collections
PYTHONPATH=. python scripts/setup_qdrant.py

# Indexer le vault
PYTHONPATH=. python scripts/index_obsidian.py ./vault_example
```

---

## 7. Personnalisation des Poids et Scores

### Dans `config/rag_config.yaml`

Chaque base a deux paramètres principaux :

```yaml
BASE_1:
  base_weight: 1.2    # Poids de base (0.0-2.0)
  trust_score: 0.95   # Score de confiance (0.0-1.0)
```

- **base_weight** : Influence la priorité de sélection (plus élevé = plus important)
- **trust_score** : Influence l'arbitrage des contradictions (plus élevé = plus fiable)

### Poids Dynamiques

Vous pouvez booster certaines bases en fonction des mots-clés :

```yaml
dynamic_weights:
  keyword_boosts:
    - keywords: ["architecture", "système", "conception"]
      boost_bases: ["Technical_Docs"]
      multiplier: 1.5  # Multiplie le poids par 1.5
    - keywords: ["projet", "roadmap"]
      boost_bases: ["My_Projects"]
      multiplier: 1.5
```

---

## 8. Création de Modes Personnalisés

### Dans `config/settings.yaml`

```yaml
modes:
  fast:
    reflection: false
    graph_depth: 0
    top_k: 6
    contradiction_check: false
    bm25_enabled: true
    vector_enabled: true
    graph_enabled: false
  
  balanced:
    reflection: true
    graph_depth: 1
    top_k: 10
    contradiction_check: false
    bm25_enabled: true
    vector_enabled: true
    graph_enabled: true
  
  deep:
    reflection: true
    graph_depth: 2
    top_k: 16
    contradiction_check: true
    bm25_enabled: true
    vector_enabled: true
    graph_enabled: true
  
  # Votre mode personnalisé
  custom:
    reflection: true
    graph_depth: 3
    top_k: 20
    contradiction_check: true
    bm25_enabled: true
    vector_enabled: true
    graph_enabled: true
```

### Utilisation

```bash
# Utiliser votre mode personnalisé
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Ma question", "mode": "custom"}'
```

---

## 9. Structuration de vos Notes Obsidian

### Bonnes Pratiques

#### 1. Utiliser le Frontmatter YAML

```yaml
---
type: concept          # Type de note (concept, project, resource, etc.)
domain: BASE_1         # Base à laquelle appartient la note
status: canonical      # Statut (canonical, beta, alpha, speculative, deprecated)
importance_score: 0.8 # Score d'importance (0.0-1.0)
trust_score: 0.95     # Score de confiance (0.0-1.0)
recency_score: 0.6    # Score de fraîcheur (0.0-1.0)
usage_frequency: 12    # Fréquence d'utilisation
contradiction_score: 0.1 # Score de contradiction
last_indexed: 2025-01-01
title: Titre de ma note
tags: [tag1, tag2]
created: 2025-01-01T00:00:00
---
```

#### 2. Utiliser les Wikilinks

Créez des liens entre vos notes avec la syntaxe Obsidian :

```markdown
# Ma Note

Cette note est liée à [[Autre Note]] et [[Un Autre Concept]].

## Détails

Voir aussi : [[Note Connexe]] pour plus d'informations.
```

#### 3. Organiser par Domaines

```
vault_example/
├── USER_DATA/
│   ├── mon_profil.md
│   ├── mes_préférences.md
│   └── auto-generated/
│
├── Technical_Docs/
│   ├── architecture.md
│   ├── api_reference.md
│   └── best_practices.md
│
├── My_Projects/
│   ├── projet_a/
│   │   ├── spec.md
│   │   └── roadmap.md
│   └── projet_b/
│       └── docs.md
│
└── Resources/
    ├── tutorials/
    └── references/
```

#### 4. Statistiques Recommandées

| Statut | Description | Trust Score Recommandé |
|--------|-------------|----------------------|
| canonical | Information validée | 0.9-1.0 |
| beta | En cours de validation | 0.7-0.8 |
| alpha | Théorie/hypothèse | 0.5-0.6 |
| speculative | Idée non vérifiée | 0.3-0.4 |
| deprecated | Information obsolète | 0.0-0.2 |

---

## 10. Indexation et Test

### Première Indexation

```bash
# Configurer Qdrant (si ce n'est pas déjà fait)
PYTHONPATH=. python scripts/setup_qdrant.py

# Indexer le vault
PYTHONPATH=. python scripts/index_obsidian.py ./vault_example

# Vérifier les collections Qdrant
curl http://localhost:6333/collections
```

### Tester une Requête

```bash
# Health check
curl http://localhost:8000/api/health

# Lister les bases disponibles
curl http://localhost:8000/api/rags

# Poser une question
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Explique moi l\'architecture du système",
    "mode": "balanced",
    "rags": ["USER_DATA", "Technical_Docs"]
  }'
```

### Re-indexer après modification

```bash
# Si vous avez ajouté/modifié des notes
PYTHONPATH=. python scripts/index_obsidian.py ./vault_example

# Ou via l'API
curl -X POST http://localhost:8000/index/rebuild
```

---

## 🔧 Dépannage

### Problème : Les nouvelles bases ne sont pas détectées

**Solution :**
1. Vérifiez que le dossier existe dans `vault_example/`
2. Vérifiez que la configuration est correcte dans `rag_config.yaml`
3. Re-indexez le vault : `PYTHONPATH=. python scripts/index_obsidian.py ./vault_example`

### Problème : Erreur de collection Qdrant

**Solution :**
1. Supprimez le dossier `data/qdrant`
2. Redémarrez Qdrant
3. Relancez `setup_qdrant.py`

### Problème : Les notes ne s'indexent pas

**Solution :**
1. Vérifiez que les fichiers sont bien au format `.md`
2. Vérifiez que le frontmatter est valide (YAML correct)
3. Vérifiez les permissions des fichiers

### Problème : Ollama non détecté

**Solution :**
1. Vérifiez que Ollama est démarré : `ollama serve`
2. Vérifiez le port : `curl http://localhost:11434/api/tags`
3. Vérifiez que le modèle est installé : `ollama list`

---

## 📝 Exemple Complet

### Scénario : Création d'une base "Mathématiques"

#### 1. Créer la structure

```bash
mkdir -p vault_example/Mathematics
```

#### 2. Ajouter des notes

```markdown
# vault_example/Mathematics/algebra.md
---
type: concept
domain: Mathematics
status: canonical
importance_score: 0.9
trust_score: 0.95
title: Algèbre Linéaire
tags: [math, linear-algebra]
---

# Algèbre Linéaire

## Concepts de base

- Espaces vectoriels
- Matrices et déterminants
- Valeurs propres et vecteurs propres

Voir aussi : [[Calcul Différentiel]]
```

#### 3. Configurer la base

```yaml
# Dans config/rag_config.yaml
rags:
  Mathematics:
    path: "vault_example/Mathematics"
    collection: "rag_mathematics"
    required: false
    base_weight: 1.0
    trust_score: 0.9
    description: "Notes et concepts mathématiques"
    color: "#E91E63"
    icon: "∫"

# Mettre à jour les mappings
domain_rags:
  math: ["USER_DATA", "Mathematics"]
  default: ["USER_DATA", "BASE_1", "BASE_2", "Mathematics"]

selection_priority:
  - BASE_1
  - BASE_2
  - Mathematics
```

#### 4. Reconfigurer et indexer

```bash
# Supprimer l'ancienne configuration Qdrant
rm -rf data/qdrant

# Redémarrer Qdrant
docker run -d -p 6333:6333 -v "$(pwd)/data/qdrant:/qdrant/storage" qdrant/qdrant

# Configurer les collections
PYTHONPATH=. python scripts/setup_qdrant.py

# Indexer
PYTHONPATH=. python scripts/index_obsidian.py ./vault_example
```

#### 5. Tester

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Quelles sont les propriétés des espaces vectoriels ?",
    "mode": "balanced",
    "rags": ["USER_DATA", "Mathematics"]
  }'
```

---

## 💡 Conseils

1. **Commencez petit** : Commencez avec 2-3 bases avant d'en ajouter davantage
2. **Testez régulièrement** : Vérifiez que chaque nouvelle base fonctionne correctement
3. **Documentez vos bases** : Ajoutez une description claire dans `rag_config.yaml`
4. **Équilibrez les poids** : Ne donnez pas un poids trop élevé à une seule base
5. **Utilisez des noms clairs** : Les noms des bases doivent être explicites
6. **Sauvegardez vos configurations** : Faites des copies de sauvegarde avant les modifications majeures

---

## 📚 Ressources

- [Documentation Qdrant](https://qdrant.tech/documentation/)
- [Documentation Ollama](https://github.com/ollama/ollama)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Obsidian Help](https://help.obsidian.md/)

---

*Guide de personnalisation - Multi-RAG Obsidian*
*Dernière mise à jour : 2025-05-10*
