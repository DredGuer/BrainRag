#!/bin/bash

# =============================================================================
# Multi-RAG Obsidian - Script de lancement complet
# =============================================================================

set -e

# Couleurs
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Fonctions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[OK]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# =============================================================================
# 1. Vérification de l'environnement Python
# =============================================================================

log_info "Configuration de l'environnement Python..."

# Chemin du venv
VENV_PATH="./.venv"

# Créer un virtual environment si ce n'est pas déjà fait
if [ ! -d "$VENV_PATH" ]; then
    log_info "Création d'un virtual environment dans $VENV_PATH..."
    python3 -m venv "$VENV_PATH"
    log_success "Virtual environment créé"
fi

# Activer le venv
source "$VENV_PATH/bin/activate"

# Mettre à jour pip dans le venv
log_info "Mise à jour de pip dans le venv..."
pip install --upgrade pip > /dev/null 2>&1
log_success "pip mis à jour"

# =============================================================================
# 2. Vérification des dépendances système
# =============================================================================

log_info "Vérification des dépendances système..."

if ! command -v docker &> /dev/null; then
    log_error "Docker n'est pas installé. Installez Docker d'abord."
    exit 1
fi

if ! command -v python3 &> /dev/null; then
    log_error "Python 3 n'est pas installé."
    exit 1
fi

# =============================================================================
# 3. Installation des dépendances Python
# =============================================================================

log_info "Vérification des dépendances Python..."
if [ ! -f "requirements.txt" ]; then
    log_error "Fichier requirements.txt introuvable."
    exit 1
fi

pip install -q -r requirements.txt 2>/dev/null && log_success "Dépendances Python installées" || {
    log_warning "Installation des dépendances..."
    pip install -r requirements.txt
    log_success "Dépendances Python installées"
}

# =============================================================================
# 4. Démarrage de Qdrant
# =============================================================================

log_info "Démarrage de Qdrant..."

# Créer le répertoire de stockage si nécessaire
QDRANT_STORAGE="./data/qdrant"
mkdir -p "$QDRANT_STORAGE"

if docker ps -q -f name=qdrant | grep -q .; then
    log_success "Qdrant est déjà en cours d'exécution"
else
    # Utiliser un nom de volume sans espaces pour éviter les problèmes
    docker run -d \
        --name qdrant \
        -p 6333:6333 \
        -v "$(pwd)/data/qdrant:/qdrant/storage" \
        qdrant/qdrant:latest > /dev/null 2>&1
    
    # Attendre que Qdrant soit prêt
    for i in {1..30}; do
        if curl -s http://localhost:6333/health > /dev/null; then
            log_success "Qdrant démarré avec succès"
            break
        fi
        sleep 1
        if [ $i -eq 30 ]; then
            log_error "Impossible de démarrer Qdrant"
            exit 1
        fi
    done
fi

# =============================================================================
# 5. Vérification d'Ollama
# =============================================================================

log_info "Vérification d'Ollama..."
if ! curl -s http://localhost:11434/api/version > /dev/null; then
    log_warning "Ollama n'est pas démarré."
    log_warning "Pour l'activer :"
    log_warning "  1. ollama serve (dans un autre terminal)"
    log_warning "  2. ollama pull mistral"
fi

# =============================================================================
# 6. Configuration des collections Qdrant
# =============================================================================

log_info "Configuration des collections Qdrant..."
PYTHONPATH=. python scripts/setup_qdrant.py 2>/dev/null && log_success "Collections Qdrant configurées" || {
    log_warning "Échec de la configuration des collections (ignorez si déjà configuré)"
}

# =============================================================================
# 7. Indexation du vault Obsidian
# =============================================================================

log_info "Indexation du vault Obsidian..."
PYTHONPATH=. python scripts/index_obsidian.py && log_success "Vault indexé" || {
    log_error "Échec de l'indexation du vault"
    exit 1
}

# =============================================================================
# 8. Démarrage de l'API
# =============================================================================

log_info "Démarrage de l'API Multi-RAG Obsidian..."
log_info "API disponible sur : http://localhost:8000"
log_info "Docs Swagger : http://localhost:8000/docs"
log_info "Health check : http://localhost:8000/health"
log_info ""
log_info "Appuyez sur Ctrl+C pour arrêter l'API"
log_info ""

exec uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
