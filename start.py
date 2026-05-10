#!/usr/bin/env python3
"""
Multi-RAG Obsidian - Script de lancement Python
Alternative à run.sh pour les systèmes sans bash
"""

import subprocess
import sys
import time
import requests
from pathlib import Path

def log_info(msg: str):
    print(f"[INFO] {msg}")


def log_success(msg: str):
    print(f"[OK] {msg}")


def log_warning(msg: str):
    print(f"[WARNING] {msg}")


def log_error(msg: str):
    print(f"[ERROR] {msg}")
    sys.exit(1)


def check_docker():
    """Check if Docker is installed and running"""
    try:
        subprocess.run(["docker", "--version"], capture_output=True, check=True)
        return True
    except Exception:
        return False


def check_qdrant():
    """Check if Qdrant is running"""
    try:
        response = requests.get("http://localhost:6333/health", timeout=1)
        return response.status_code == 200
    except Exception:
        return False


def start_qdrant():
    """Start Qdrant container"""
    log_info("Démarrage de Qdrant...")
    
    # Check if already running
    result = subprocess.run(
        ["docker", "ps", "-q", "-f", "name=qdrant"],
        capture_output=True, text=True
    )
    
    if result.stdout.strip():
        log_success("Qdrant est déjà en cours d'exécution")
        return
    
    # Start Qdrant
    subprocess.run(
        [
            "docker", "run", "-d",
            "--name", "qdrant",
            "-p", "6333:6333",
            "-v", f"{Path.cwd()}/data/qdrant:/qdrant/storage",
            "qdrant/qdrant:latest"
        ],
        capture_output=True
    )
    
    # Wait for Qdrant to be ready
    for i in range(30):
        if check_qdrant():
            log_success("Qdrant démarré avec succès")
            return
        time.sleep(1)
    
    log_error("Impossible de démarrer Qdrant")


def check_ollama():
    """Check if Ollama is running"""
    try:
        response = requests.get("http://localhost:11434/api/version", timeout=1)
        return response.status_code == 200
    except Exception:
        return False


def check_requirements():
    """Check and install Python requirements"""
    log_info("Vérification des dépendances Python...")
    
    if not Path("requirements.txt").exists():
        log_error("Fichier requirements.txt introuvable")
    
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
            capture_output=True, check=True
        )
        log_success("Dépendances Python vérifiées")
    except subprocess.CalledProcessError:
        log_info("Installation des dépendances...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
            check=True
        )
        log_success("Dépendances Python installées")


def setup_qdrant_collections():
    """Setup Qdrant collections"""
    log_info("Configuration des collections Qdrant...")
    try:
        subprocess.run([sys.executable, "scripts/setup_qdrant.py"], check=True)
        log_success("Collections Qdrant configurées")
    except subprocess.CalledProcessError as e:
        log_warning(f"Échec configuration collections: {e}")


def index_vault():
    """Index Obsidian vault"""
    log_info("Indexation du vault Obsidian...")
    try:
        subprocess.run([sys.executable, "scripts/index_obsidian.py"], check=True)
        log_success("Vault indexé")
    except subprocess.CalledProcessError as e:
        log_error(f"Échec de l'indexation: {e}")


def start_api():
    """Start FastAPI server"""
    log_info("Démarrage de l'API Multi-RAG Obsidian...")
    log_info("API disponible sur : http://localhost:8000")
    log_info("Docs Swagger : http://localhost:8000/docs")
    log_info("Health check : http://localhost:8000/health")
    log_info("")
    log_info("Appuyez sur Ctrl+C pour arrêter")
    log_info("")
    
    subprocess.run(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--reload", "--host", "0.0.0.0", "--port", "8000"],
        check=True
    )


def main():
    print("=" * 60)
    print("Multi-RAG Obsidian - Script de lancement")
    print("=" * 60)
    print()
    
    # Check Docker
    if not check_docker():
        log_error("Docker n'est pas installé. Installez Docker d'abord.")
    
    # Check Python requirements
    check_requirements()
    
    # Start Qdrant
    if not check_qdrant():
        start_qdrant()
    else:
        log_success("Qdrant est déjà en cours d'exécution")
    
    # Check Ollama
    if not check_ollama():
        log_warning("Ollama n'est pas démarré.")
        log_warning("Essayez : ollama serve")
        log_warning("Puis : ollama pull mistral")
    else:
        log_success("Ollama est démarré")
    
    # Setup Qdrant collections
    setup_qdrant_collections()
    
    # Index vault
    index_vault()
    
    # Start API
    start_api()


if __name__ == "__main__":
    main()
