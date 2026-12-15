#!/usr/bin/env bash
# ==============================================================================
# Clarix AI Photo Enhancer — Ubuntu Linux Deployment Script
# Tested for Oracle Cloud Ampere A1 (ARM64, 4 OCPU / 24 GB RAM) & x86_64 Ubuntu 22.04/24.04
#
# Usage:
#   chmod +x backend/deploy_ubuntu.sh
#   sudo ./backend/deploy_ubuntu.sh clarix.duckdns.org
# ==============================================================================
set -euo pipefail

DOMAIN="${1:-clarix.duckdns.org}"
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_DIR="${APP_DIR}/backend"
VENV_DIR="${BACKEND_DIR}/.venv"
SERVICE_USER="${SUDO_USER:-$USER}"
SERVICE_NAME="clarix-ai"
PORT="8000"

echo "==> Deploying Clarix AI Backend"
echo "    App Dir : ${APP_DIR}"
echo "    Domain  : ${DOMAIN}"
echo "    User    : ${SERVICE_USER}"

echo "==> 1/5 Installing Ubuntu system dependencies..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y \
  python3 \
  python3-venv \
  python3-pip \
  libgl1 \
  libglib2.0-0 \
  libgomp1 \
  nginx \
  certbot \
  python3-certbot-nginx \
  curl

echo "==> 2/5 Creating Python virtual environment & installing dependencies..."
sudo -u "${SERVICE_USER}" python3 -m venv "${VENV_DIR}"
sudo -u "${SERVICE_USER}" "${VENV_DIR}/bin/pip" install --upgrade pip wheel setuptools
sudo -u "${SERVICE_USER}" "${VENV_DIR}/bin/pip" install -r "${BACKEND_DIR}/requirements.txt"

echo "==> 3/5 Pre-creating weights directory..."
sudo -u "${SERVICE_USER}" mkdir -p "${BACKEND_DIR}/weights"

echo "==> 4/5 Configuring systemd service (${SERVICE_NAME}.service)..."
cat > "/etc/systemd/system/${SERVICE_NAME}.service" <<EOF
[Unit]
Description=Clarix AI Photo Enhancer FastAPI Backend
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${SERVICE_USER}
WorkingDirectory=${BACKEND_DIR}
Environment="PATH=${VENV_DIR}/bin:/usr/local/bin:/usr/bin:/bin"
Environment="OMP_NUM_THREADS=4"
Environment="MKL_NUM_THREADS=4"
Environment="CLARIX_CPU_THREADS=4"
Environment="CLARIX_MAX_CONCURRENCY=1"
Environment="CLARIX_ESRGAN_VARIANT=x4plus"
ExecStart=${VENV_DIR}/bin/uvicorn server:app --host 127.0.0.1 --port ${PORT} --workers 1 --timeout-keep-alive 120
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable "${SERVICE_NAME}"
systemctl restart "${SERVICE_NAME}"

echo "==> 5/5 Configuring Nginx reverse proxy for ${DOMAIN}..."
cat > "/etc/nginx/sites-available/${SERVICE_NAME}" <<EOF
server {
    listen 80;
    server_name ${DOMAIN};

    client_max_body_size 25M;

    location /api/ {
        proxy_pass http://127.0.0.1:${PORT}/api/;
        proxy_http_version 1.1;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_connect_timeout 30s;
        proxy_send_timeout 300s;
        proxy_read_timeout 300s;
    }

    location / {
        root ${APP_DIR};
        index index.html;
        try_files \$uri \$uri/ /index.html;
    }
}
EOF

ln -sf "/etc/nginx/sites-available/${SERVICE_NAME}" "/etc/nginx/sites-enabled/${SERVICE_NAME}"
rm -f /etc/nginx/sites-enabled/default
nginx -t
systemctl reload nginx

echo ""
echo "==> Verifying backend health..."
sleep 2
curl -fsS "http://127.0.0.1:${PORT}/api/health" && echo ""
echo ""
echo "=========================================================================="
echo "Clarix AI Backend is LIVE on http://${DOMAIN}"
echo "Next step — enable free HTTPS with Let's Encrypt:"
echo "  sudo certbot --nginx -d ${DOMAIN}"
echo ""
echo "Useful commands:"
echo "  sudo systemctl status ${SERVICE_NAME}"
echo "  sudo journalctl -u ${SERVICE_NAME} -f"
echo "=========================================================================="
