"""
Multi-RAG Obsidian - Main FastAPI Application

Système de mémoire cognitive modulaire pour LLM local avec :
- Multi-RAG par domaine
- Boucle de réflexion
- Graphe Obsidian
- Contradiction Engine
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from app.core.config import get_settings
from app.core.logging import setup_logging, get_logger
from app.api import api_router
from app.db.qdrant import get_qdrant_client, reset_qdrant_client

# Setup logging
setup_logging()
logger = get_logger(__name__)

# Get settings
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup
    logger.info("🚀 Démarrage de Multi-RAG Obsidian...")
    
    # Test Qdrant connection
    try:
        qdrant = get_qdrant_client()
        qdrant.get_collections()
        logger.info("✅ Connexion Qdrant OK")
    except Exception as e:
        logger.warning(f"⚠️  Impossible de se connecter à Qdrant: {e}")
    
    logger.info(f"📊 Configuration chargée: {settings.app.environment}")
    logger.info(f"🎯 Modèle par défaut: {settings.ollama.default_model}")
    
    yield
    
    # Shutdown
    logger.info("🛑 Arrêt de Multi-RAG Obsidian...")
    reset_qdrant_client()


# Create FastAPI app with lifespan
app = FastAPI(
    title=settings.app.name,
    description="Système de mémoire cognitive modulaire pour LLM local - Multi-RAG Obsidian",
    version="0.1.0",
    debug=settings.app.debug,
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # TODO: Restreindre en production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routers
app.include_router(api_router, prefix="/api")
app.include_router(api_router)


# Global exception handler
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.error(f"Validation error: {exc.errors()}")
    return JSONResponse(
        status_code=422,
        content={
            "error": "Validation error",
            "detail": exc.errors(),
        },
    )


# Root endpoint
@app.get("/", tags=["root"])
async def root():
    """Root endpoint - welcomes and redirects to docs"""
    return {
        "message": "Bienvenue sur Multi-RAG Obsidian API",
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/health",
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.app.host,
        port=settings.app.port,
        reload=settings.app.debug,
        log_config=None,  # Use structlog instead
    )
