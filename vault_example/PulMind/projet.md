---
type: concept
domain: PULMIND
status: canonical
importance_score: 0.9
trust_score: 0.9
recency_score: 0.85
usage_frequency: 35
tags: [projet, PulMind, recherche]
created: 2025-01-05T00:00:00
title: Projet PulMind
---

# Projet PulMind

## Description

PulMind est un projet de recherche visant à implémenter les principes du [[Lore NVNC|lore]] dans un système concret de cognition augmentée.

## Objectifs Principaux

1. **Créer un système de mémoire cognitive** capable de:
   - Stocker des connaissances de manière structurée
   - Retrouver l'information de manière contextuelle
   - Apprendre de chaque interaction
   - Évoluer avec le temps

2. **Implémenter l'architecture Multi-RAG** telle que décrite dans [[Architecture RAG Personnel|architecture_rag]]

3. **Développer des interfaces** pour:
   - L'interaction naturelle avec le système
   - La visualisation du graphe de connaissances
   - La gestion des contradictions

## Architecture Technique

### Composants Principaux

```
┌─────────────────────────────────────────────────────────┐
│                      PulMind Core                         │
├─────────────────────────────────────────────────────────┤
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐ │
│  │  Memory  │  │  Reason  │  │  Create  │  │ Connect  │ │
│  │  Module │  │  Module  │  │  Module  │  │  Module  │ │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘ │
└─────────────────────────────────────────────────────────┘
         │              │              │              │
         ▼              ▼              ▼              ▼
┌─────────────────────────────────────────────────────────┐
│                    Multi-RAG Obsidian                      │
│  (Système de mémoire externe basé sur Obsidian + Qdrant)   │
└─────────────────────────────────────────────────────────┘
```

### Modules

#### 1. Memory Module
- Gestion des collections Qdrant
- Indexation des notes Obsidian
- Recherche hybride (vectorielle + lexicale)

#### 2. Reason Module
- Analyse d'intention
- Détection de contradictions
- Arbitrage et prise de décision

#### 3. Create Module
- Génération de contenu
- Synthèse de réponses
- Création de nouvelles notes

#### 4. Connect Module
- Interface API (FastAPI)
- Interface CLI
- Intégration avec d'autres systèmes

## Roadmap

| Phase | Objectif | Statut | Date Cible |
|-------|----------|--------|------------|
| Phase 1 | Mise en place de l'infrastructure de base | ✅ Terminé | 2025-01 |
| Phase 2 | Implémentation du Multi-RAG | 🚧 En cours | 2025-02 |
| Phase 3 | Détection de contradictions | ⏳ Planifié | 2025-03 |
| Phase 4 | Exploration de graphe | ⏳ Planifié | 2025-04 |
| Phase 5 | Boucle de réflexion complète | ⏳ Planifié | 2025-05 |
| Phase 6 | Interface utilisateur | ⏳ Planifié | 2025-06 |
| Phase 7 | Tests et optimisation | ⏳ Planifié | 2025-07 |
| Phase 8 | Déploiement production | ⏳ Planifié | 2025-08 |

## Relations

- **NVNC**: Fournit la vision et les concepts théoriques
- **USER**: Contient mes notes personnelles et préférences
- **IA**: Contient les connaissances techniques nécessaires
- **META**: Stocke les raisonnements et apprentissages du système

## Ressources

- [[Lore NVNC|lore]] - Fondations théoriques
- [[Guide des LLM Locaux|llm_guide]] - Configuration technique
- [[Architecture RAG Personnel|architecture_rag]] - Architecture du système

---
*Projet en développement actif*
