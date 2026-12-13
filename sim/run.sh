#!/usr/bin/env bash
# Запуск демо: поднимает сервер CARLA (если не запущен) и открывает окно с детекцией.
# Сервер, запущенный этим скриптом, гасится при выходе из демо — иначе он молча грузит видеокарту.
# Параметры передаются в demo.py, например: ./run.sh --map Town03 --record demo.mp4
set -e
cd "$(dirname "$0")"
CARLA=${CARLA_ROOT:-$HOME/carla}  # папка CARLA 0.9.16
if ! ss -ltn | grep -q ":2000 "; then
    echo "Запускаю CARLA (Vulkan, Epic)..."
    "$CARLA/CarlaUE4.sh" -vulkan -quality-level=Epic -RenderOffScreen -nosound > "$CARLA/server.log" 2>&1 &
    trap 'pkill -x CarlaUE4-Linux-' EXIT  # имя процесса обрезано до 15 символов; -f убил бы и свою команду
    until ss -ltn | grep -q ":2000 "; do sleep 1; done
    sleep 15  # карта догружается после открытия порта
fi
.venv/bin/python demo.py "$@"
