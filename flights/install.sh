#!/usr/bin/env bash
# Install or update the bot as a systemd service. Safe to run again.
set -euo pipefail

APP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE=/etc/flights-bot.env
VENV=/opt/flights-bot-venv

[ "$(id -u)" = 0 ] || { echo "Запустите от root"; exit 1; }

apt-get update -q
apt-get install -y -q python3 python3-venv
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' ||
    { echo "Нужен Python 3.10 или новее, здесь $(python3 --version)"; exit 1; }

python3 -m venv "$VENV"
"$VENV/bin/pip" install -q -r "$APP/requirements.txt"

touch "$ENV_FILE"
chmod 600 "$ENV_FILE"

# Ask only for what is missing; the input is not shown on screen
ask() {
    local name=$1 prompt=$2 value
    grep -q "^$name=." "$ENV_FILE" && return
    read -rsp "$prompt: " value
    echo
    sed -i "/^$name=/d" "$ENV_FILE"
    printf '%s=%s\n' "$name" "$value" >> "$ENV_FILE"
}
ask FLIGHTS_BOT_TOKEN "Токен бота от @BotFather (ввод не виден)"
ask TRAVELPAYOUTS_TOKEN "Токен Travelpayouts (ввод не виден)"
ask OWNER_ID "Ваш Telegram ID, цифрами (не знаете — просто Enter)"

cat > /etc/systemd/system/flights-bot.service <<UNIT
[Unit]
Description=Cheap flights from Bishkek, Telegram bot
Wants=network-online.target
After=network-online.target

[Service]
ExecStart=$VENV/bin/python $APP/bot.py
EnvironmentFile=$ENV_FILE
DynamicUser=yes
StateDirectory=flights-bot
Restart=always
RestartSec=30

[Install]
WantedBy=multi-user.target
UNIT

systemctl daemon-reload
systemctl enable -q flights-bot
systemctl restart flights-bot
sleep 5
if systemctl is-active -q flights-bot; then
    echo "Бот запущен. Отправьте ему /start в Telegram."
else
    echo "Бот не запустился, причина:"
    journalctl -u flights-bot -n 20 --no-pager
    exit 1
fi
