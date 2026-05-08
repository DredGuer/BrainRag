# Guide de Création du Système Multi-RAG Obsidian

> Document de référence complet pour construire le système de A à Z.
> Couvre : environnement, architecture, code, configuration, tests, déploiement.

---

## 1. Vue d'ensemble de la Construction

### Ordre de priorité recommandé

```
Phase 1 — Fondations        : Environnement + Indexation + Qdrant
Phase 2 — MVP Query         : RAG_USER + Query simple + API basique
Phase 3 — Multi-RAG         : Collections séparées + Fusion RRF
Phase 4 — Graphe Obsidian   : Wikilinks + BFS + Score graphe
Phase 5 — Réflexion         : Axes + Reranking + Synthèse
Phase 6 — Mémoire           : Sauvegarde auto + Session + Meta
Phase 7 — Contradiction      : Détection + Arbitrage + Affichage
Phase 8 — Production         : Tests + Optimisations + Docs
```

**Règle d'or :** ne pas passer à la phase suivante sans que la précédente soit stable et testée.

---

## 2. Phase 1 — Environnement et Fondations

### 2.1 Prérequis système

```bash
# Python 3.11+
python --version

# Docker
docker --version

# Ollama
curl -fsSL https://ollama.ai/install.sh | sh
ollama pull mistral
ollama pull mistral-nemo   # optionnel, pour la synthèse

# Vérifier Ollama
curl http://localhost:11434/api/version
```

### 2.2 Initialisation du projet

```bash
mkdir multi-rag-obsidian && cd multi-rag-obsidian

python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

pip install --upgrade pip
```

### 2.3 `requirements.txt`

```txt
# API
fastapi>=0.110.0
uvicorn[standard]>=0.27.0
pydantic>=2.0.0
pydantic-settings>=2.0.0

# LLM
ollama>=0.1.0

# Vector DB
qdrant-client>=1.7.0

# Embeddings
sentence-transformers>=2.6.0
torch>=2.0.0

# Obsidian / Markdown
python-frontmatter>=1.1.0
pyyaml>=6.0.0

# Graphe
networkx>=3.2.0

# Recherche
rank-bm25>=0.2.2

# CLI
typer>=0.9.0
rich>=13.0.0

# Watcher
watchdog>=3.0.0

# DB locale
aiosqlite>=0.19.0

# Logging
structlog>=24.0.0

# Cache (optionnel)
redis>=5.0.0

# Utils
python-dotenv>=1.0.0
httpx>=0.26.0
```

```bash
pip install -r requirements.txt
```

### 2.4 Lancer Qdrant

```bash
# Démarrage simple
docker run -d \
  --name qdrant \
  -p 6333:6333 \
  -v $(pwd)/data/qdrant:/qdrant/storage \
  qdrant/qdrant

# Vérifier
curl http://localhost:6333/health
```

### 2.5 Structure de dossiers initiale

```bash
mkdir -p app/{api,core,indexing,retrieval,reasoning,memory,obsidian,llm,db}
mkdir -p config scripts tests cli vault_example/{USER/auto-generated,IA,PulMind,NVNC}
touch app/__init__.py app/main.py
touch config/settings.yaml config/rag_config.yaml config/prompts.yaml config/scoring.yaml
touch .env .env.example docker-compose.yml
```

---

## 3. Phase 2 — Indexation et MVP Query

### 3.1 Parser Markdown (`app/indexing/markdown_parser.py`)

Responsabilités :
- Lire les fichiers `.md` du vault
- Extraire le frontmatter YAML
- Extraire les wikilinks `[[...]]`
- Nettoyer le contenu texte

```python
import frontmatter
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class ParsedNote:
    path: str
    title: str
    content: str
    metadata: dict
    wikilinks: list[str]
    tags: list[str]
    domain: Optional[str] = None
    trust_score: float = 0.8
    importance_score: float = 0.5

def extract_wikilinks(content: str) -> list[str]:
    """Extrait tous les [[wikilinks]] d'un contenu Markdown."""
    pattern = r'\[\[([^\]]+)\]\]'
    matches = re.findall(pattern, content)
    return [m.split('|')[0].strip() for m in matches]

def parse_note(file_path: Path) -> ParsedNote:
    post = frontmatter.load(str(file_path))
    meta = dict(post.metadata)
    return ParsedNote(
        path=str(file_path),
        title=meta.get('title', file_path.stem),
        content=post.content,
        metadata=meta,
        wikilinks=extract_wikilinks(post.content),
        tags=meta.get('tags', []),
        domain=meta.get('domain'),
        trust_score=float(meta.get('trust_score', 0.8)),
        importance_score=float(meta.get('importance_score', 0.5)),
    )
```

### 3.2 Chunker (`app/indexing/chunker.py`)

```python
from dataclasses import dataclass

@dataclass
class Chunk:
    text: str
    note_path: str
    chunk_index: int
    metadata: dict

def chunk_note(note, chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Découpe une note en chunks avec overlap."""
    text = note.content
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(Chunk(
                text=chunk_text,
                note_path=note.path,
                chunk_index=idx,
                metadata={
                    **note.metadata,
                    'title': note.title,
                    'wikilinks': note.wikilinks,
                    'domain': note.domain,
                    'trust_score': note.trust_score,
                    'importance_score': note.importance_score,
                }
            ))
        start += chunk_size - overlap
        idx += 1
    return chunks
```

### 3.3 Embeddings + Indexeur (`app/indexing/indexer.py`)

```python
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
import uuid

class Indexer:
    def __init__(self, qdrant_host="localhost", qdrant_port=6333,
                 model_name="BAAI/bge-m3"):
        self.qdrant = QdrantClient(host=qdrant_host, port=qdrant_port)
        self.model = SentenceTransformer(model_name)
        self.vector_size = self.model.get_sentence_embedding_dimension()

    def ensure_collection(self, collection_name: str):
        existing = [c.name for c in self.qdrant.get_collections().collections]
        if collection_name not in existing:
            self.qdrant.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE
                )
            )

    def index_chunks(self, chunks: list, collection_name: str):
        self.ensure_collection(collection_name)
        texts = [c.text for c in chunks]
        embeddings = self.model.encode(texts, batch_size=32, show_progress_bar=True)
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=emb.tolist(),
                payload={
                    'text': chunk.text,
                    'note_path': chunk.note_path,
                    'chunk_index': chunk.chunk_index,
                    **chunk.metadata
                }
            )
            for chunk, emb in zip(chunks, embeddings)
        ]
        self.qdrant.upsert(collection_name=collection_name, points=points)
        return len(points)
```

### 3.4 Watcher (`app/indexing/watcher.py`)

```python
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
import time

class VaultHandler(FileSystemEventHandler):
    def __init__(self, indexer, rag_config):
        self.indexer = indexer
        self.rag_config = rag_config

    def on_modified(self, event):
        if event.src_path.endswith('.md'):
            self._reindex(event.src_path)

    def on_created(self, event):
        if event.src_path.endswith('.md'):
            self._reindex(event.src_path)

    def _reindex(self, path: str):
        # Détecter le RAG selon le dossier
        for rag_name, rag_cfg in self.rag_config.items():
            if rag_cfg['path'] in path:
                from app.indexing.markdown_parser import parse_note
                from app.indexing.chunker import chunk_note
                from pathlib import Path
                note = parse_note(Path(path))
                chunks = chunk_note(note)
                self.indexer.index_chunks(chunks, rag_cfg['collection'])
                break

def start_watcher(vault_path: str, indexer, rag_config: dict):
    handler = VaultHandler(indexer, rag_config)
    observer = Observer()
    observer.schedule(handler, vault_path, recursive=True)
    observer.start()
    return observer
```

---

## 4. Phase 3 — Multi-RAG et Fusion

### 4.1 RAG Selector (`app/retrieval/rag_selector.py`)

```python
import yaml
from pathlib import Path

class RAGSelector:
    def __init__(self, config_path: str = "config/rag_config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

    def select_rags(self, intent: dict) -> list[str]:
        """Sélectionne les RAGs pertinents selon l'intention détectée."""
        domains = intent.get('domains', [])
        selected = set()

        # RAG_USER toujours obligatoire
        selected.add('USER')

        # Ajouter les RAGs correspondant aux domaines détectés
        for domain in domains:
            domain_rags = self.config.get('domain_rags', {})
            selected.update(domain_rags.get(domain, []))

        # Ajouter META si complexité haute
        if intent.get('complexity') == 'high':
            selected.add('META')

        return list(selected)

    def get_weight(self, rag_name: str) -> float:
        return self.config['rags'].get(rag_name, {}).get('base_weight', 1.0)

    def get_trust_score(self, rag_name: str) -> float:
        return self.config['rags'].get(rag_name, {}).get('trust_score', 0.8)
```

### 4.2 Retriever hybride (`app/retrieval/hybrid_retriever.py`)

```python
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

class HybridRetriever:
    def __init__(self, qdrant_client, embedding_model):
        self.qdrant = qdrant_client
        self.model = embedding_model

    def vector_search(self, query: str, collection: str, top_k: int = 8) -> list[dict]:
        query_vec = self.model.encode(query).tolist()
        results = self.qdrant.search(
            collection_name=collection,
            query_vector=query_vec,
            limit=top_k,
            with_payload=True
        )
        return [{'text': r.payload['text'], 'score': r.score,
                 'path': r.payload.get('note_path', ''),
                 'metadata': r.payload} for r in results]

    def bm25_search(self, query: str, candidates: list[dict], top_k: int = 8) -> list[dict]:
        if not candidates:
            return []
        corpus = [c['text'].split() for c in candidates]
        bm25 = BM25Okapi(corpus)
        scores = bm25.get_scores(query.split())
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [{'**score_bm25**': score, **doc} for doc, score in ranked[:top_k]]

    def search(self, query: str, collection: str, top_k: int = 8) -> list[dict]:
        vector_results = self.vector_search(query, collection, top_k * 2)
        hybrid = self.bm25_search(query, vector_results, top_k)
        return hybrid
```

### 4.3 Fusion RRF (`app/retrieval/fusion.py`)

```python
def reciprocal_rank_fusion(result_lists: list[list[dict]],
                            weights: list[float] = None,
                            k: int = 60) -> list[dict]:
    """
    Reciprocal Rank Fusion pondérée.
    Fusionne plusieurs listes de résultats en un classement unique.
    """
    if weights is None:
        weights = [1.0] * len(result_lists)

    scores = {}
    doc_map = {}

    for result_list, weight in zip(result_lists, weights):
        for rank, doc in enumerate(result_list):
            doc_id = doc.get('path', '') + str(doc.get('chunk_index', 0))
            rrf_score = weight * (1.0 / (k + rank + 1))
            scores[doc_id] = scores.get(doc_id, 0) + rrf_score
            doc_map[doc_id] = doc

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [{'**rrf_score**': score, **doc_map[doc_id]} for doc_id, score in ranked]
```

---

## 5. Phase 4 — Graphe Obsidian

### 5.1 Construction du graphe (`app/obsidian/graph.py`)

```python
import networkx as nx
from pathlib import Path

class ObsidianGraph:
    def __init__(self, vault_path: str):
        self.vault_path = Path(vault_path)
        self.graph = nx.DiGraph()
        self._build()

    def _build(self):
        """Construit le graphe à partir de tous les wikilinks du vault."""
        import frontmatter, re
        for md_file in self.vault_path.rglob('*.md'):
            post = frontmatter.load(str(md_file))
            note_id = str(md_file.relative_to(self.vault_path))
            self.graph.add_node(note_id, path=str(md_file))
            links = re.findall(r'\[\[([^\]]+)\]\]', post.content)
            for link in links:
                link_clean = link.split('|')[0].strip()
                self.graph.add_edge(note_id, link_clean)

    def explore_bfs(self, start_nodes: list[str],
                    max_depth: int = 2,
                    max_nodes: int = 25) -> list[str]:
        """BFS à partir des notes de départ, retourne les nœuds voisins."""
        visited = set()
        queue = [(node, 0) for node in start_nodes if node in self.graph]
        result = []

        while queue and len(result) < max_nodes:
            node, depth = queue.pop(0)
            if node in visited or depth > max_depth:
                continue
            visited.add(node)
            result.append(node)
            if depth < max_depth:
                for neighbor in self.graph.neighbors(node):
                    if neighbor not in visited:
                        queue.append((neighbor, depth + 1))

        return result

    def get_stats(self) -> dict:
        return {
            'nodes': self.graph.number_of_nodes(),
            'edges': self.graph.number_of_edges(),
            'density': nx.density(self.graph),
        }
```

---

## 6. Phase 5 — Boucle de Réflexion

### 6.1 Query Analyzer (`app/reasoning/query_analyzer.py`)

```python
import json

ANALYZE_PROMPT = """
Analyse cette question et retourne UNIQUEMENT un JSON valide, sans explication.

Question : {question}

Domaines disponibles : IA, PULMIND, NVNC, USER, META

JSON attendu :
{{
  "intent": "string (architecture_design|explanation|comparison|debug|creative)",
  "domains": ["liste des domaines pertinents"],
  "requires_user_context": true/false,
  "requires_graph_exploration": true/false,
  "requires_contradiction_check": true/false,
  "complexity": "low|medium|high",
  "axes": [
    {{
      "name": "nom de l'axe",
      "keywords": ["mots-clés"],
      "rags": ["RAGs à interroger"]
    }}
  ]
}}
"""

class QueryAnalyzer:
    def __init__(self, llm_client):
        self.llm = llm_client

    def analyze(self, question: str) -> dict:
        prompt = ANALYZE_PROMPT.format(question=question)
        response = self.llm.generate(prompt)
        try:
            return json.loads(response.strip())
        except json.JSONDecodeError:
            # Fallback minimal
            return {
                "intent": "general",
                "domains": ["IA"],
                "requires_user_context": True,
                "requires_graph_exploration": False,
                "requires_contradiction_check": False,
                "complexity": "medium",
                "axes": [{"name": "Principal", "keywords": [question], "rags": ["USER", "IA"]}]
            }
```

### 6.2 Boucle de réflexion (`app/reasoning/reflection_loop.py`)

```python
from dataclasses import dataclass, field

@dataclass
class ReflectionResult:
    response: str
    sources: list[dict]
    rags_used: list[str]
    confidence: float
    contradictions: list[dict]
    axes: list[dict]
    generated_note_path: str = ""

class ReflectionLoop:
    def __init__(self, query_analyzer, rag_selector, hybrid_retriever,
                 graph, reranker, contradiction_checker, llm_client,
                 memory_writer=None):
        self.analyzer = query_analyzer
        self.selector = rag_selector
        self.retriever = hybrid_retriever
        self.graph = graph
        self.reranker = reranker
        self.contradiction = contradiction_checker
        self.llm = llm_client
        self.memory_writer = memory_writer

    def run(self, message: str, mode: str = "balanced",
            create_note: bool = True) -> ReflectionResult:
        # 1. Analyser l'intention
        intent = self.analyzer.analyze(message)
        axes = intent.get('axes', [])

        # 2. Sélectionner les RAGs
        selected_rags = self.selector.select_rags(intent)

        # 3. Recherche hybride par axe
        all_results = []
        for axis in axes:
            for rag_name in axis.get('rags', []):
                if rag_name not in selected_rags:
                    continue
                rag_cfg = self.selector.config['rags'].get(rag_name, {})
                collection = rag_cfg.get('collection', f'rag_{rag_name.lower()}')
                results = self.retriever.search(
                    query=axis['name'] + ' ' + ' '.join(axis.get('keywords', [])),
                    collection=collection
                )
                weight = self.selector.get_weight(rag_name)
                for r in results:
                    r['rag'] = rag_name
                    r['weight'] = weight
                all_results.extend(results)

        # 4. Explorer le graphe Obsidian si requis
        if intent.get('requires_graph_exploration') and mode != 'fast':
            source_paths = [r.get('path', '') for r in all_results[:5]]
            graph_nodes = self.graph.explore_bfs(source_paths)
            # Ajouter les notes du graphe comme contexte supplémentaire
            all_results.extend([{'text': f'[graphe] {n}', 'path': n,
                                  'score': 0.3, 'rag': 'GRAPH'} for n in graph_nodes])

        # 5. Reranking
        ranked = self.reranker.rank(all_results, query=message)

        # 6. Détection de contradictions
        contradictions = []
        if intent.get('requires_contradiction_check') and mode == 'deep':
            contradictions = self.contradiction.check(ranked[:10])

        # 7. Construire le contexte et synthétiser
        context = self._build_context(ranked[:12])
        response = self._synthesize(message, context, contradictions, intent)

        # 8. Sauvegarder dans Obsidian
        note_path = ""
        if create_note and self.memory_writer:
            note_path = self.memory_writer.save(
                question=message,
                response=response,
                rags_used=selected_rags,
                axes=axes,
                contradictions=contradictions
            )

        return ReflectionResult(
            response=response,
            sources=ranked[:12],
            rags_used=selected_rags,
            confidence=self._compute_confidence(ranked),
            contradictions=contradictions,
            axes=axes,
            generated_note_path=note_path
        )

    def _build_context(self, results: list[dict]) -> str:
        parts = []
        for i, r in enumerate(results):
            parts.append(f"[{i+1}] ({r.get('rag','?')}) {r.get('text','')[:400]}")
        return "\n\n".join(parts)

    def _synthesize(self, question: str, context: str,
                    contradictions: list, intent: dict) -> str:
        contradiction_block = ""
        if contradictions:
            contradiction_block = "\n\nCONFLITS DÉTECTÉS :\n" + \
                "\n".join([f"- {c['description']}" for c in contradictions])

        prompt = f"""Tu es un assistant expert en raisonnement augmenté.

CONTEXTE (sources sélectionnées) :
{context}
{contradiction_block}

QUESTION : {question}

Réponds de manière structurée, sourcée et personnalisée.
Si des conflits ont été détectés, mentionne-les explicitement.
"""
        return self.llm.generate(prompt)

    def _compute_confidence(self, results: list[dict]) -> float:
        if not results:
            return 0.0
        top_scores = [r.get('score', 0) for r in results[:5]]
        return round(sum(top_scores) / len(top_scores), 2)
```

---

## 7. Phase 6 — Mémoire et Sauvegarde

### 7.1 Memory Writer (`app/memory/memory_writer.py`)

```python
from pathlib import Path
from datetime import datetime
import hashlib

class MemoryWriter:
    def __init__(self, auto_generated_path: str):
        self.path = Path(auto_generated_path)
        self.path.mkdir(parents=True, exist_ok=True)

    def save(self, question: str, response: str, rags_used: list,
             axes: list, contradictions: list) -> str:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        q_hash = hashlib.md5(question.encode()).hexdigest()[:6]
        filename = f"Query-{timestamp}-{q_hash}.md"
        filepath = self.path / filename

        rags_yaml = '\n  - '.join([''] + rags_used)
        contradiction_block = "Aucune contradiction détectée."
        if contradictions:
            contradiction_block = "\n".join([f"- {c['description']}" for c in contradictions])

        content = f"""---
type: rag_answer
auto: true
created: {datetime.now().isoformat()}
question_hash: "{q_hash}"
rags_used:{rags_yaml}
confidence: null
feedback: null
---

# Question

{question}

# Réponse

{response}

# Contradictions détectées

{contradiction_block}

# Sources

{chr(10).join([f"- Axe : {a['name']}" for a in axes])}
"""
        filepath.write_text(content, encoding='utf-8')
        return str(filepath)
```

---

## 8. Phase 7 — Contradiction Engine

### 8.1 Contradiction Checker (`app/reasoning/contradiction_checker.py`)

```python
import json

CONTRADICTION_PROMPT = """
Analyse ces sources et identifie les contradictions factuelles.
Retourne UNIQUEMENT un JSON valide.

Sources :
{sources}

JSON attendu :
{{
  "contradictions": [
    {{
      "source_a": "chemin ou description de la source A",
      "source_b": "chemin ou description de la source B",
      "description": "description du conflit",
      "severity": "low|medium|high",
      "recommendation": "explication ou arbitrage suggéré"
    }}
  ]
}}
"""

class ContradictionChecker:
    def __init__(self, llm_client, trust_scores: dict = None):
        self.llm = llm_client
        self.trust_scores = trust_scores or {}

    def check(self, results: list[dict]) -> list[dict]:
        if len(results) < 2:
            return []

        sources_text = "\n".join([
            f"[{i+1}] RAG={r.get('rag','?')} PATH={r.get('path','?')}\n{r.get('text','')[:200]}"
            for i, r in enumerate(results[:8])
        ])

        prompt = CONTRADICTION_PROMPT.format(sources=sources_text)
        response = self.llm.generate(prompt)

        try:
            data = json.loads(response.strip())
            contradictions = data.get('contradictions', [])
            # Arbitrage selon trust_score
            for c in contradictions:
                rag_a = next((r.get('rag') for r in results
                              if r.get('path','') in c.get('source_a','')), None)
                rag_b = next((r.get('rag') for r in results
                              if r.get('path','') in c.get('source_b','')), None)
                trust_a = self.trust_scores.get(rag_a, 0.7)
                trust_b = self.trust_scores.get(rag_b, 0.7)
                if trust_a > trust_b:
                    c['arbitrage'] = f"Source A ({rag_a}) préférée (trust={trust_a})"
                elif trust_b > trust_a:
                    c['arbitrage'] = f"Source B ({rag_b}) préférée (trust={trust_b})"
                else:
                    c['arbitrage'] = "Exposer les deux versions à l'utilisateur"
            return contradictions
        except json.JSONDecodeError:
            return []
```

---

## 9. Phase 8 — API FastAPI

### 9.1 Routes principales (`app/api/routes_query.py`)

```python
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

router = APIRouter()

class QueryRequest(BaseModel):
    question: str
    mode: str = "balanced"      # fast | balanced | deep
    rags: Optional[list[str]] = None
    include_user: bool = True
    save_to_obsidian: bool = True

class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    rags_used: list[str]
    confidence: float
    contradictions: list[dict]
    generated_note: Optional[str] = None

@router.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    from app.core.container import get_reflection_loop
    loop = get_reflection_loop()
    try:
        result = loop.run(
            message=req.question,
            mode=req.mode,
            create_note=req.save_to_obsidian
        )
        return QueryResponse(
            answer=result.response,
            sources=result.sources,
            rags_used=result.rags_used,
            confidence=result.confidence,
            contradictions=result.contradictions,
            generated_note=result.generated_note_path
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/health")
async def health():
    return {"status": "ok"}
```

### 9.2 `app/main.py`

```python
from fastapi import FastAPI
from app.api.routes_query import router as query_router

app = FastAPI(
    title="Multi-RAG Obsidian",
    description="Système de mémoire cognitive modulaire pour LLM local",
    version="0.1.0"
)

app.include_router(query_router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

---

## 10. Scripts de Setup

### `scripts/setup_qdrant.py`

```python
import yaml
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance

def setup_collections(config_path="config/rag_config.yaml",
                      vector_size=768):  # 768 pour bge-m3
    with open(config_path) as f:
        config = yaml.safe_load(f)

    client = QdrantClient(host="localhost", port=6333)
    existing = [c.name for c in client.get_collections().collections]

    for rag_name, rag_cfg in config['rags'].items():
        collection = rag_cfg['collection']
        if collection not in existing:
            client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
            )
            print(f"Collection créée : {collection}")
        else:
            print(f"Collection existante : {collection}")

if __name__ == "__main__":
    setup_collections()
```

### `scripts/index_obsidian.py`

```python
import yaml
from pathlib import Path
from app.indexing.markdown_parser import parse_note
from app.indexing.chunker import chunk_note
from app.indexing.indexer import Indexer

def index_vault(settings_path="config/settings.yaml",
                rag_config_path="config/rag_config.yaml"):
    with open(settings_path) as f:
        settings = yaml.safe_load(f)
    with open(rag_config_path) as f:
        rag_config = yaml.safe_load(f)

    indexer = Indexer(
        qdrant_host=settings['qdrant']['host'],
        qdrant_port=settings['qdrant']['port'],
        model_name=settings['embeddings']['model']
    )

    vault_path = Path(settings['vault']['path'])
    total = 0

    for rag_name, rag_cfg in rag_config['rags'].items():
        rag_path = vault_path / rag_cfg['path'].replace('vault/', '')
        if not rag_path.exists():
            continue
        for md_file in rag_path.rglob('*.md'):
            note = parse_note(md_file)
            chunks = chunk_note(note,
                chunk_size=settings['chunking']['chunk_size'],
                overlap=settings['chunking']['chunk_overlap'])
            n = indexer.index_chunks(chunks, rag_cfg['collection'])
            total += n
            print(f"  [{rag_name}] {md_file.name} → {n} chunks")

    print(f"\nTotal : {total} chunks indexés")

if __name__ == "__main__":
    index_vault()
```

---

## 11. Tests

### Structure des tests

```bash
pytest tests/ -v --cov=app --cov-report=term-missing
```

### `tests/test_retrieval.py` (exemple)

```python
import pytest
from app.retrieval.fusion import reciprocal_rank_fusion

def test_rrf_basic():
    list1 = [{'path': 'a', 'chunk_index': 0, 'score': 0.9},
             {'path': 'b', 'chunk_index': 0, 'score': 0.7}]
    list2 = [{'path': 'b', 'chunk_index': 0, 'score': 0.8},
             {'path': 'c', 'chunk_index': 0, 'score': 0.6}]
    result = reciprocal_rank_fusion([list1, list2])
    assert len(result) > 0
    assert result[0]['path'] == 'b'  # 'b' apparaît dans les deux listes

def test_rrf_with_weights():
    list1 = [{'path': 'a', 'chunk_index': 0, 'score': 0.9}]
    list2 = [{'path': 'b', 'chunk_index': 0, 'score': 0.9}]
    result = reciprocal_rank_fusion([list1, list2], weights=[2.0, 1.0])
    assert result[0]['path'] == 'a'  # list1 a le poids double
```

---

## 12. Déploiement Production

### Docker Compose complet

```yaml
version: "3.9"

services:
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
    volumes:
      - ./data/qdrant:/qdrant/storage
    restart: unless-stopped

  redis:
    image: redis:alpine
    ports:
      - "6379:6379"
    restart: unless-stopped

  api:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./vault:/app/vault
      - ./config:/app/config
    environment:
      - OLLAMA_HOST=http://host.docker.internal:11434
      - QDRANT_HOST=qdrant
      - REDIS_HOST=redis
    depends_on:
      - qdrant
      - redis
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
```

---

## 13. Checklist de Validation par Phase

### Phase 1 — Fondations
- [ ] Python 3.11+ installé
- [ ] Qdrant accessible sur port 6333
- [ ] Ollama + mistral fonctionnels
- [ ] Dépendances installées sans erreur

### Phase 2 — MVP
- [ ] Parser Markdown extrait frontmatter + wikilinks
- [ ] Chunker produit des chunks cohérents
- [ ] Indexeur crée des points dans Qdrant
- [ ] RAG_USER toujours présent dans les résultats

### Phase 3 — Multi-RAG
- [ ] Collections Qdrant séparées par domaine
- [ ] Fusion RRF pondérée fonctionnelle
- [ ] Poids USER=2.0 appliqué correctement

### Phase 4 — Graphe
- [ ] Graphe NetworkX construit depuis les wikilinks
- [ ] BFS retourne des voisins pertinents
- [ ] Profondeur max respectée

### Phase 5 — Réflexion
- [ ] QueryAnalyzer retourne du JSON valide
- [ ] Axes de recherche générés correctement
- [ ] Pipeline complet question → réponse sourcée

### Phase 6 — Mémoire
- [ ] Notes auto-générées dans USER/auto-generated/
- [ ] Métadonnées YAML correctes
- [ ] Déduplication des questions fonctionne

### Phase 7 — Contradiction Engine
- [ ] Conflits détectés entre sources contradictoires
- [ ] Arbitrage selon trust_score correct
- [ ] Affichage transparent des conflits

### Phase 8 — Production
- [ ] Tests passent avec couverture > 70%
- [ ] API REST répond correctement
- [ ] Docker Compose stable
- [ ] Latence mode fast < 3s

---

## 14. Métriques Cibles

| Métrique | MVP (v0.1) | Production (v1.0) |
|---|---|---|
| Latence mode fast | < 5s | < 2s |
| Latence mode deep | < 30s | < 15s |
| Précision RAG (top-3 pertinent) | 60% | 80% |
| RAG_USER inclus | 100% | 100% |
| Couverture tests | 40% | 75% |
| Uptime | local | 99% |

---

## 15. Ressources et Références

- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [Sentence-Transformers — bge-m3](https://huggingface.co/BAAI/bge-m3)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Ollama Models](https://ollama.ai/library)
- [NetworkX Documentation](https://networkx.org/)
- [Reciprocal Rank Fusion (papier original)](https://dl.acm.org/doi/10.1145/1571941.1572114)
- [Ostrom Commons Governance](https://en.wikipedia.org/wiki/Governing_the_Commons) — analogie avec la gestion des RAGs partagés

---

*Document généré dans le cadre du projet NVNC Core — Multi-RAG Obsidian*
