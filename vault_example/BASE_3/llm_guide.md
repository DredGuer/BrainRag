---
type: concept
domain: BASE_3
status: canonical
importance_score: 0.85
trust_score: 0.85
recency_score: 0.8
usage_frequency: 30
tags: [LLM, guide, technical]
created: 2025-01-03T00:00:00
title: Local LLM Guide
---

# Local LLM Guide with Ollama

## Recommended Models

### For Intent Analysis
- **YOUR_PREFERRED_MODEL:7b** - Light and fast, good for classification
- **qwen2.5:7b** - Excellent understanding of French

### For Synthesis
- **YOUR_PREFERRED_MODEL:12b** - Very good for long generation
- **llama3.1:8b** - Balanced, good compromise

### For Production
- **qwen2.5:14b** - Best overall quality
- **llama3.1:70b** - State-of-the-art (requires a lot of RAM)

## Ollama Configuration

```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Pull a model
ollama pull YOUR_PREFERRED_MODEL

# Check available models
ollama list

# Start the server (automatic on startup)
ollama serve
```

## Generation Parameters

### For Analysis (query_analyzer)
```json
{
  "temperature": 0.3,
  "top_p": 0.9,
  "max_tokens": 1024
}
```

### For Synthesis (synthesizer)
```json
{
  "temperature": 0.8,
  "top_p": 0.9,
  "max_tokens": 4096
}
```

### For Contradiction Detection
```json
{
  "temperature": 0.2,
  "top_p": 0.9,
  "max_tokens": 1536
}
```

## Best Practices

1. **Cache embeddings**: Use a cache to avoid re-calculating embeddings
2. **Batch requests**: Send multiple embeddings in a single request
3. **Limit context**: Don't pass more than 32k tokens in context
4. **Handle errors**: Ollama can crash with prompts that are too long

## Troubleshooting

### Ollama not responding
- Check if the service is running: `ollama serve`
- Check the port: default 11434
- Check logs: `journalctl -u ollama -f`

### Model not found
- Explicitly pull: `ollama pull model-name`
- Check list: `ollama list`

### Memory error
- Reduce `max_tokens`
- Use a smaller model
- Increase RAM allocated to Docker (if applicable)

## Integration with Multi-RAG

The Multi-RAG Obsidian system uses Ollama for:
1. **Intent Analysis** - Understand the question and generate axes
2. **Contradiction Detection** - Identify conflicts between sources
3. **Final Synthesis** - Generate the answer from context

See also: [[Personal RAG Architecture|architecture_rag]]

---
*Guide for local LLM setup and configuration*
