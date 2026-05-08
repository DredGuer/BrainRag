---
type: concept
domain: IA
status: canonical
importance_score: 0.85
trust_score: 0.85
recency_score: 0.8
usage_frequency: 30
tags: [LLM, guide, technique]
created: 2025-01-03T00:00:00
title: Guide des LLM Locaux
---

# Guide des LLM Locaux avec Ollama

## Modèles Recommandés

### Pour l'analyse d'intention
- **mistral:7b** - Léger et rapide, bon pour la classification
- **qwen2.5:7b** - Excellente compréhension du français

### Pour la synthèse
- **mistral-nemo:12b** - Très bon pour la génération longue
- **llama3.1:8b** - Équilibré, bon compromis

### Pour la production
- **qwen2.5:14b** - Meilleure qualité globale
- **llama3.1:70b** - State-of-the-art (nécessite beaucoup de RAM)

## Configuration Ollama

```bash
# Installer Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Télécharger un modèle
ollama pull mistral
ollama pull mistral-nemo

# Vérifier les modèles disponibles
ollama list

# Démarrer le serveur (automatique au démarrage)
```

## Paramètres de Génération

### Pour l'analyse (query_analyzer)
```json
{
  "temperature": 0.3,
  "top_p": 0.9,
  "max_tokens": 1024
}
```

### Pour la synthèse (synthesizer)
```json
{
  "temperature": 0.8,
  "top_p": 0.9,
  "max_tokens": 4096
}
```

### Pour la détection de contradictions
```json
{
  "temperature": 0.2,
  "top_p": 0.9,
  "max_tokens": 1536
}
```

## Bonnes Pratiques

1. **Cachez les embeddings**: Utilisez un cache pour éviter de re-calculer les embeddings
2. **Batch les requêtes**: Envoyez plusieurs embeddings en une seule requête
3. **Limitez le contexte**: Ne passez pas plus de 32k tokens en contexte
4. **Gérez les erreurs**: Ollama peut planter avec des prompts trop longs

## Dépannage

### Ollama ne répond pas
- Vérifier que le service est démarré: `ollama serve`
- Vérifier le port: par défaut 11434
- Vérifier les logs: `journalctl -u ollama -f`

### Modèle introuvable
- Télécharger explicitement: `ollama pull nom-du-modèle`
- Vérifier la liste: `ollama list`

### Erreur de mémoire
- Réduire le `max_tokens`
- Utiliser un modèle plus petit
- Augmenter la RAM allouée à Docker (si applicable)

## Intégration avec Multi-RAG

Le système Multi-RAG Obsidian utilise Ollama pour:
1. **Analyse d'intention** - Comprendre la question et générer les axes
2. **Détection de contradictions** - Identifier les conflits entre sources
3. **Synthèse finale** - Générer la réponse à partir du contexte

Voir aussi: [[Architecture RAG Personnel|architecture_rag]]
