# Prompt — Étapes Clés du Système Multi-RAG Obsidian

> Prompt de référence utilisable directement avec un LLM (Claude, GPT-5, Gemini) pour guider la construction ou la compréhension du système.

---

## Prompt Principal — Génération de Code par Étape

```
Tu es un expert en architecture RAG, LLM local et systèmes de mémoire cognitive.

Je construis un système appelé "Multi-RAG Obsidian". Voici le contexte complet :

## Objectif
Transformer un vault Obsidian (notes Markdown avec wikilinks) en mémoire cognitive active pour un LLM local (Ollama/Mistral). Le système doit :
- Indexer les notes dans Qdrant (une collection par domaine de connaissance)
- Toujours inclure le RAG_USER (mémoire personnelle, poids x2)
- Explorer le graphe de wikilinks [[...]] pour enrichir le contexte
- Générer des axes de recherche via LLM avant de chercher
- Fusionner les résultats avec RRF pondéré
- Détecter les contradictions entre sources
- Sauvegarder les réponses dans Obsidian automatiquement

## Stack technique
- Python 3.11 + FastAPI + Uvicorn
- Qdrant (vector DB, collections séparées par RAG)
- sentence-transformers BAAI/bge-m3 (embeddings)
- Ollama + mistral (LLM local)
- NetworkX (graphe wikilinks)
- rank-bm25 (recherche lexicale)
- watchdog (indexation automatique)
- Pydantic + YAML (configuration)

## Architecture des RAGs
- RAG_USER   : mémoire personnelle, obligatoire, weight=2.0, trust=0.9
- RAG_IA     : connaissances IA/LLM, weight=1.0, trust=0.8
- RAG_PULMIND: projet PulMind, weight=1.0, trust=0.85
- RAG_NVNC   : lore et univers NVNC, weight=1.2, trust=0.95
- RAG_META   : raisonnements passés, weight=0.7, trust=0.75

## Pipeline de réponse (10 étapes)
1. Réception de la question
2. Analyse d'intention → JSON (intent, domains, axes)
3. Sélection hiérarchique des RAGs (USER toujours inclus)
4. Génération d'axes de recherche (LLM → JSON)
5. Récupération hybride par axe (vectorielle + BM25)
6. Exploration graphe Obsidian (BFS sur wikilinks, max_depth=2)
7. Reranking composite (score = vectoriel*0.35 + bm25*0.15 + graphe*0.15 + rag*0.15 + importance*0.10 + récence*0.05 + feedback*0.05)
8. Détection des contradictions (LLM → arbitrage par trust_score)
9. Synthèse finale (LLM avec contexte filtré)
10. Sauvegarde dans USER/auto-generated/ (note Markdown avec frontmatter YAML)

## Modes de profondeur
- fast     : pas de réflexion, graph_depth=0, top_k=6
- balanced : réflexion=true, graph_depth=1, top_k=10
- deep     : réflexion=true, graph_depth=2, contradiction=true, top_k=16

---

INSTRUCTION : [INSÉRER ICI LA DEMANDE SPÉCIFIQUE]

Exemples d'instructions :
- "Code-moi le module `contradiction_checker.py` complet avec tests"
- "Génère le `docker-compose.yml` optimisé pour la production"
- "Explique comment fonctionne la fusion RRF pondérée dans ce contexte"
- "Crée le script de migration de vault Obsidian existant vers ce système"
- "Optimise la latence du mode fast pour passer sous 2 secondes"
```

---

## Prompt Diagnostic — Analyser une Question dans le Système

```
Tu es le moteur de raisonnement du système Multi-RAG Obsidian.

Analyse la question suivante et produis le JSON d'analyse d'intention.

Domaines disponibles : IA, PULMIND, NVNC, USER, META

Règles :
- USER est TOUJOURS requis (requires_user_context = true systématiquement)
- Si la question concerne le lore ou l'univers → inclure NVNC
- Si la question concerne l'architecture technique → inclure IA
- Si la question concerne PulMind → inclure PULMIND
- complexity=high si la question croise 3 domaines ou plus
- Générer entre 2 et 4 axes de recherche distincts et non-redondants

Question : {QUESTION}

Retourne UNIQUEMENT ce JSON, sans explication ni markdown :
{
  "intent": "...",
  "domains": [...],
  "requires_user_context": true,
  "requires_graph_exploration": ...,
  "requires_contradiction_check": ...,
  "complexity": "...",
  "axes": [
    {
      "name": "...",
      "keywords": [...],
      "rags": [...]
    }
  ]
}
```

---

## Prompt Synthèse — Réponse Finale

```
Tu es un assistant expert en raisonnement augmenté opérant sur le système Multi-RAG Obsidian.

Tu as reçu les éléments suivants :

QUESTION INITIALE :
{question}

CONTEXTE RÉCUPÉRÉ (sources sélectionnées et rerankées) :
{context}

CONTRADICTIONS DÉTECTÉES :
{contradictions}

DOMAINES CONSULTÉS : {rags_used}
CONFIANCE GLOBALE : {confidence}

Règles de réponse :
1. Réponds de façon structurée avec des sections claires
2. Cite tes sources avec des références [1], [2], etc.
3. Si des contradictions existent, expose-les explicitement et indique l'arbitrage
4. Adapte le niveau de détail à la complexité de la question
5. Si le contexte est insuffisant, dis-le clairement plutôt qu'inventer
6. Termine par des "Pistes complémentaires" si pertinent

Réponse :
```

---

## Prompt Contradiction — Détection et Arbitrage

```
Tu es le moteur de détection de contradictions du système Multi-RAG Obsidian.

Analyse les sources suivantes et identifie les contradictions factuelles ou conceptuelles.

Sources :
{sources}

Trust scores par RAG :
- RAG_USER   : 0.90
- RAG_NVNC   : 0.95
- RAG_PULMIND: 0.85
- RAG_IA     : 0.80
- RAG_META   : 0.75

Pour chaque contradiction :
1. Identifie les deux sources en conflit
2. Décris le conflit précisément
3. Évalue la sévérité (low/medium/high)
4. Propose un arbitrage basé sur le trust_score et la récence

Retourne UNIQUEMENT ce JSON :
{
  "contradictions": [
    {
      "source_a": "...",
      "source_b": "...",
      "description": "...",
      "severity": "low|medium|high",
      "arbitrage": "...",
      "recommendation": "..."
    }
  ]
}

Si aucune contradiction : retourner {"contradictions": []}
```

---

## Prompt Mémoire — Génération de Note Obsidian

```
Tu génères une note Obsidian structurée pour la mémoire du système Multi-RAG Obsidian.

Données :
- Question posée : {question}
- Réponse générée : {response}
- RAGs utilisés : {rags_used}
- Axes de recherche : {axes}
- Contradictions détectées : {contradictions}
- Confiance : {confidence}
- Hash : {question_hash}
- Date : {timestamp}

Génère une note Markdown avec frontmatter YAML complet, respectant ce format :

---
type: rag_answer
auto: true
created: {timestamp}
question_hash: "{question_hash}"
rags_used:
  - {rags_list}
confidence: {confidence}
feedback: null
tags: [auto-generated, rag-answer]
---

# Question

{question}

# Réponse synthétique

{response}

# Sources et axes de recherche

{axes_detail}

# Contradictions détectées

{contradictions_detail}

# Notes futures

{future_notes}
```

---

## Prompt Reranking — Scoring des Résultats

```
Tu es le module de reranking du système Multi-RAG Obsidian.

Pour chaque résultat de recherche, calcule un score composite selon cette formule :

score_final =
  score_vectoriel  * 0.35
+ score_bm25       * 0.15
+ score_graphe     * 0.15
+ score_rag        * 0.15
+ score_importance * 0.10
+ score_recence    * 0.05
+ score_feedback   * 0.05

Résultats bruts :
{results}

Critères de scoring :
- score_vectoriel  : similarité cosinus Qdrant (0-1)
- score_bm25       : score BM25 normalisé (0-1)
- score_graphe     : proximité dans le graphe Obsidian (0=non-lié, 1=voisin direct)
- score_rag        : trust_score du RAG source
- score_importance : importance_score du frontmatter (défaut=0.5)
- score_recence    : 1.0 si < 30 jours, 0.7 si < 180 jours, 0.5 sinon
- score_feedback   : basé sur les feedbacks utilisateur passés (défaut=0.5)

Retourne les résultats rerankés du plus pertinent au moins pertinent,
avec le score_final de chaque résultat.
Format JSON : liste d'objets avec "score_final" ajouté.
```

---

## Guide d'utilisation des prompts

### Ordre d'utilisation dans le pipeline

```
1. Prompt Diagnostic        → analyser la question, générer les axes
2. [Recherche hybride]      → vectorielle + BM25 dans Qdrant
3. [Exploration graphe]     → BFS sur wikilinks Obsidian
4. Prompt Reranking         → scorer et trier les résultats
5. Prompt Contradiction     → détecter et arbitrer les conflits
6. Prompt Synthèse          → générer la réponse finale
7. Prompt Mémoire           → sauvegarder dans Obsidian
```

### Paramètres à injecter systématiquement

| Paramètre | Source | Obligatoire |
|---|---|---|
| `{question}` | Input utilisateur | Oui |
| `{context}` | Résultats rerankés | Oui |
| `{rags_used}` | RAGSelector | Oui |
| `{confidence}` | Score moyen top-5 | Oui |
| `{contradictions}` | ContradictionChecker | Non (peut être vide) |
| `{axes}` | QueryAnalyzer | Oui |
| `{timestamp}` | datetime.now() | Oui (pour notes) |
| `{question_hash}` | md5(question)[:6] | Oui (pour notes) |

---

*Prompts conçus pour le projet NVNC Core — Multi-RAG Obsidian v0.1*
