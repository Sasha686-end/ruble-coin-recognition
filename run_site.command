#!/bin/bash
cd "$(dirname "$0")" || exit 1

fail() {
    echo "Запуск прерван. Ошибка указана выше."
    read -r -p "Нажмите Enter, чтобы закрыть окно."
    exit 1
}

if [ ! -x ".venv/bin/python" ]; then
    python3 -m venv .venv || fail
fi

if ! .venv/bin/python -c "import torch, torchvision, cv2, pillow_heif, PIL" 2>/dev/null; then
    .venv/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 || fail
    .venv/bin/python -m pip install -r .devcontainer/requirements.txt || fail
fi

echo "Сайт откроется после загрузки модели. Для остановки нажмите Ctrl+C."
.venv/bin/python -m app.web --open-browser || fail
