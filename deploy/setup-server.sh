#!/usr/bin/env bash
# Разовая подготовка сервера (Ubuntu/Debian), запускать от root; повторный запуск безопасен.
# Использование: ssh root@<сервер> 'bash -s' -- "'<публичный ключ для деплоя>'" < deploy/setup-server.sh
set -euo pipefail

deploy_key="${1:-}" # можно добавить позже, запустив скрипт ещё раз
export DEBIAN_FRONTEND=noninteractive

apt-get update -q
apt-get install -yq ca-certificates curl ufw

if ! docker compose version >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com -o /root/get-docker.sh
  sh /root/get-docker.sh
  rm /root/get-docker.sh
fi
systemctl enable --now docker

# На сервере с 1 ГБ памяти без swap Redis и приложение могут упереться в OOM.
if [ -z "$(swapon --show --noheadings)" ]; then
  fallocate -l 1G /swapfile
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

# GitHub Actions ходит под этим пользователем, а не под root.
id deploy >/dev/null 2>&1 || useradd --create-home --shell /bin/bash deploy
usermod -aG docker deploy
install -d -m 700 -o deploy -g deploy /home/deploy/.ssh
keys=/home/deploy/.ssh/authorized_keys
touch "$keys"
if [ -n "$deploy_key" ] && ! grep -qxF "$deploy_key" "$keys"; then
  echo "$deploy_key" >> "$keys"
fi
chown deploy:deploy "$keys"
chmod 600 "$keys"

install -d -m 750 -o deploy -g deploy /opt/checkmate

# Порт SSH берём из действующей настройки, чтобы не закрыть себе доступ.
ssh_port="$(sshd -T | awk '$1 == "port" && !found++ { print $2 }')"
ufw allow "${ssh_port}/tcp"
# 80 нужен для редиректа на HTTPS и проверки Let's Encrypt.
ufw allow 80/tcp
ufw allow 443/tcp
ufw --force enable

docker --version
docker compose version
ufw status
