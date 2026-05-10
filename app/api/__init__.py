"""
API routes for Multi-RAG Obsidian.
"""
from fastapi import APIRouter

# Import all routers
from .routes_query import router as query_router

# Main API router
api_router = APIRouter()
api_router.include_router(query_router)

__all__ = ["api_router", "query_router"]
