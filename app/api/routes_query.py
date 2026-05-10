"""
FastAPI routes for Multi-RAG Obsidian query endpoints.
"""

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import logging

from app.core.config import get_settings
from app.retrieval.rag_selector import RAGSelector
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import create_reranker, CompositeReranker
from app.db.qdrant import get_qdrant_client
from app.llm.ollama_client import OllamaClient
from app.obsidian.graph import ObsidianGraph

router = APIRouter(prefix="/api", tags=["query"])
logger = logging.getLogger(__name__)


# Models
class QueryRequest(BaseModel):
    question: str = Field(..., description="La question à poser au système")
    mode: str = Field(default="balanced", description="Mode de traitement: fast|balanced|deep")
    rags: Optional[List[str]] = Field(default=None, description="Liste de bases de connaissances spécifiques à interroger (ex: ['BASE_1', 'BASE_2'])")
    top_k: int = Field(default=12, ge=1, le=50, description="Nombre de résultats à retourner")


class SourceResult(BaseModel):
    text: str
    path: str
    score: float
    rag: str = Field(..., description="Nom de la base de connaissances source")
    chunk_index: int
    metadata: Dict[str, Any]


class QueryResponse(BaseModel):
    answer: Optional[str] = None
    sources: List[SourceResult]
    rags_used: List[str] = Field(default_factory=list, description="Liste des bases de connaissances utilisées")
    confidence: float
    query: str
    mode: str


# Dependencies
def get_rag_selector() -> RAGSelector:
    return RAGSelector()


def get_hybrid_retriever() -> HybridRetriever:
    from app.retrieval.vector_retriever import VectorRetriever
    from app.retrieval.bm25_retriever import BM25Retriever
    from app.db.qdrant import get_qdrant_client
    
    settings = get_settings()
    qdrant = get_qdrant_client()
    
    # Create vector retriever
    vector_retriever = VectorRetriever(
        qdrant_host=settings.qdrant.host,
        qdrant_port=settings.qdrant.port,
        model_name=settings.embeddings.model,
        device=settings.embeddings.device
    )
    vector_retriever.qdrant = qdrant  # Set qdrant client directly
    
    # Override with Ollama if configured
    if getattr(settings.embeddings, 'use_ollama', False):
        from app.indexing.ollama_embedder import OllamaEmbedder
        ollama_embedder = OllamaEmbedder(
            model=settings.embeddings.model,
            host=settings.ollama.host
        )
        # Monkey-patch the vector retriever to use Ollama
        vector_retriever.model = ollama_embedder
        vector_retriever.vector_size = ollama_embedder.vector_size
        # Override generate_query_vector to use Ollama
        import numpy as np
        def ollama_generate(query: str) -> np.ndarray:
            return ollama_embedder.embed(query)
        vector_retriever.generate_query_vector = ollama_generate
    else:
        # Initialize with SentenceTransformer
        vector_retriever.connect()
    
    bm25_retriever = BM25Retriever()
    return HybridRetriever(vector_retriever, bm25_retriever)


def get_reranker() -> CompositeReranker:
    return create_reranker()


def get_ollama_client() -> OllamaClient:
    return OllamaClient()


def get_obsidian_graph() -> ObsidianGraph:
    settings = get_settings()
    return ObsidianGraph(settings.vault.path)


@router.post("/query", response_model=QueryResponse, summary="Pose une question au système Multi-RAG")
async def query(
    request: QueryRequest,
    rag_selector: RAGSelector = Depends(get_rag_selector),
    hybrid_retriever: HybridRetriever = Depends(get_hybrid_retriever),
    reranker: Reranker = Depends(get_reranker),
    ollama: OllamaClient = Depends(get_ollama_client),
    graph: ObsidianGraph = Depends(get_obsidian_graph),
):
    """
    Endpoint principal pour poser une question au système.
    
    Le pipeline :
    1. Sélection des bases pertinentes (USER_DATA toujours inclus)
    2. Recherche hybride dans chaque base
    3. Fusion des résultats (RRF)
    4. Reranking
    5. Génération de la réponse (optionnel avec LLM)
    """
    settings = get_settings()
    
    # 1. Sélection des bases (rags)
    if request.rags:
        selected_rags = request.rags
    else:
        # Sélection par défaut : USER_DATA + toutes les autres bases configurées
        all_rags = list(rag_selector.config['rags'].keys())
        selected_rags = [r for r in all_rags if r in ['USER_DATA', 'BASE_1', 'BASE_2', 'BASE_3', 'BASE_4']]
    
    # USER_DATA doit TOUJOURS être inclus
    if 'USER_DATA' not in selected_rags:
        selected_rags.insert(0, 'USER_DATA')
    
    logger.info(f"Bases sélectionnées: {selected_rags}")
    
    # 2. Recherche hybride dans chaque base
    all_results = []
    for base_name in selected_rags:
        base_cfg = rag_selector.config['rags'].get(base_name, {})
        collection = base_cfg.get('collection', f'rag_{base_name.lower()}')
        
        try:
            results = hybrid_retriever.search(
                query=request.question,
                collection=collection,
                top_k=settings.retrieval.top_k_per_rag
            )
            
            weight = rag_selector.get_weight(base_name)
            for r in results:
                r.rag_name = base_name
                r.weight = weight  # Add weight as attribute
            all_results.extend(results)
            logger.info(f"{base_name}: {len(results)} résultats")
        except Exception as e:
            logger.warning(f"Erreur recherche {base_name}: {e}")
            continue
    
    if not all_results:
        raise HTTPException(status_code=404, detail="Aucun résultat trouvé")
    
    # 3. Fusion RRF
    result_lists = []
    weights = []
    for rag_name in selected_rags:
        rag_results = [r for r in all_results if r.rag_name == rag_name]
        if rag_results:
            # Convert HybridResult to dict for fusion compatibility
            rag_dicts = [r.to_dict() for r in rag_results]
            result_lists.append(rag_dicts)
            weights.append(rag_selector.get_weight(rag_name))
    
    if len(result_lists) > 1:
        fused_results = reciprocal_rank_fusion(result_lists, weights=weights, k=60)
    else:
        fused_results = result_lists[0] if result_lists else []
    
    # 4. Reranking
    # Convert HybridResult to dict for reranker compatibility
    fused_dicts = [r.to_dict() if hasattr(r, 'to_dict') else dict(r) for r in fused_results]
    ranked_results = reranker.rerank(fused_dicts, query=request.question)
    
    # 5. Génération de la réponse avec LLM (optionnel)
    answer = None
    if request.mode in ["balanced", "deep"]:
        try:
            context = "\n\n".join([
                f"[{i+1}] ({r.result.get('rag_name', '?') or '?'}) {r.result.get('text', '')[:500]}"
                for i, r in enumerate(ranked_results[:settings.retrieval.final_top_k])
            ])
            prompt = f"""Tu es un assistant expert. Réponds à cette question en utilisant uniquement le contexte fourni.

CONTEXTE:
{context}

QUESTION: {request.question}

Réponds de manière claire et sourcée."""
            answer = ollama.generate(prompt, model=settings.ollama.default_model)
        except Exception as e:
            logger.warning(f"Erreur génération LLM: {e}")
            answer = None
    
    # 6. Préparer la réponse
    sources = []
    for r in ranked_results[:request.top_k]:
        # r is a RerankedResult which has result (dict), final_score, components
        result_dict = r.result if hasattr(r, 'result') else r
        sources.append(SourceResult(
            text=result_dict.get('text', '')[:1000],
            path=result_dict.get('note_path', ''),
            score=float(r.final_score if hasattr(r, 'final_score') else result_dict.get('combined_score', 0)),
            rag=result_dict.get('rag_name', 'UNKNOWN'),
            chunk_index=result_dict.get('chunk_index', 0),
            metadata=result_dict.get('metadata', {})
        ))
    
    # Calculer la confiance moyenne
    top_scores = [r.final_score if hasattr(r, 'final_score') else 0 for r in ranked_results[:5]]
    confidence = round(sum(top_scores) / len(top_scores), 2) if top_scores else 0.0
    
    return QueryResponse(
        answer=answer,
        sources=sources,
        rags_used=selected_rags,
        confidence=confidence,
        query=request.question,
        mode=request.mode
    )


@router.get("/health", summary="Vérifie l'état du système")
async def health():
    """Endpoint de santé pour vérifier que l'API est opérationnelle."""
    return {
        "status": "ok",
        "version": "0.1.0",
        "system": "Multi-RAG Obsidian"
    }


@router.get("/rags", summary="Liste les RAGs disponibles")
async def list_rags(selector: RAGSelector = Depends(get_rag_selector)):
    """Retourne la liste des RAGs configurés."""
    rags = selector.config.get('rags', {})
    return {
        "rags": {name: {
            "collection": cfg.get('collection'),
            "required": cfg.get('required', False),
            "weight": cfg.get('base_weight', 1.0),
            "trust_score": cfg.get('trust_score', 0.8),
            "description": cfg.get('description', '')
        } for name, cfg in rags.items()}
    }
