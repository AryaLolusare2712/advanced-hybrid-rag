#!/usr/bin/env bash
# Bootstrap Advanced Hybrid RAG Engine (UI + FastAPI + Ollama) on an Oracle Cloud Always Free ARM64 VM.
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/ShashankS1011/advanced-hybrid-rag.git}"
APP_DIR="${APP_DIR:-$HOME/advanced-hybrid-rag}"
OLLAMA_MODEL="${OLLAMA_MODEL:-llama3.2}"
ENABLE_HTTPS="${ENABLE_HTTPS:-true}"

echo "[1/5] Checking architecture & installing Docker Engine if missing..."
ARCH="$(uname -m)"
echo "Detected architecture: ${ARCH}"

if ! command -v docker >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y ca-certificates curl gnupg git ufw
    curl -fsSL https://get.docker.com | sudo sh
    sudo usermod -aG docker "$USER" || true
fi

DOCKER_CMD="docker"
if ! docker info >/dev/null 2>&1; then
    DOCKER_CMD="sudo docker"
fi

echo "[2/5] Cloning or updating repository in ${APP_DIR}..."
if [ -d "${APP_DIR}/.git" ]; then
    git -C "${APP_DIR}" pull --ff-only
else
    git clone "${REPO_URL}" "${APP_DIR}"
fi
cd "${APP_DIR}"

echo "[3/5] Writing .env for local zero-cost Ollama execution..."
if [ ! -f ".env" ]; then
    cp .env.example .env
    sed -i "s/^LLM_PROVIDER=.*/LLM_PROVIDER=ollama/" .env
    sed -i "s|^LLM_BASE_URL=.*|LLM_BASE_URL=http://ollama:11434/v1|" .env
    sed -i "s/^LLM_MODEL=.*/LLM_MODEL=${OLLAMA_MODEL}/" .env
    sed -i "s/^PREWARM_ON_STARTUP=.*/PREWARM_ON_STARTUP=true/" .env
    echo "Created .env configured for local Ollama (${OLLAMA_MODEL})."
else
    echo "Existing .env preserved."
fi

echo "[4/5] Configuring Ubuntu UFW firewall (ports 22, 80, 443, 8000, 8501)..."
if command -v ufw >/dev/null 2>&1; then
    sudo ufw allow OpenSSH >/dev/null 2>&1 || true
    for port in 80 443 8000 8501; do
        sudo ufw allow "${port}/tcp" >/dev/null 2>&1 || true
    done
    if sudo ufw status | grep -qi "inactive"; then
        sudo ufw --force enable >/dev/null 2>&1 || true
    fi
fi

echo "[5/5] Starting UI, FastAPI, Ollama (and Caddy HTTPS proxy) via Docker Compose..."
if [ "${ENABLE_HTTPS}" = "true" ] && [ -f "deploy/oracle-arm/docker-compose.caddy.yml" ]; then
    PUBLIC_IP="${PUBLIC_IP:-$(curl -fsS https://checkip.amazonaws.com || hostname -I | awk '{print $1}')}"
    export DOMAIN_HOST="${DOMAIN_HOST:-${PUBLIC_IP}.sslip.io}"
    ${DOCKER_CMD} compose -f docker-compose.yml -f deploy/oracle-arm/docker-compose.caddy.yml --profile ollama up -d --build
else
    ${DOCKER_CMD} compose --profile ollama up -d --build
fi

echo "Pulling Ollama model '${OLLAMA_MODEL}' into persistent volume..."
${DOCKER_CMD} exec hybrid-rag-ollama ollama pull "${OLLAMA_MODEL}"

PUBLIC_IP="${PUBLIC_IP:-$(curl -fsS https://checkip.amazonaws.com || echo 'YOUR_VM_IP')}"
echo ""
echo "Deployment complete!"
if [ "${ENABLE_HTTPS}" = "true" ]; then
    echo "  HTTPS UI  : https://${PUBLIC_IP}.sslip.io"
    echo "  HTTPS API : https://${PUBLIC_IP}.sslip.io/api/health"
fi
echo "  Direct UI : http://${PUBLIC_IP}:8501"
echo "  Direct API: http://${PUBLIC_IP}:8000/docs"
