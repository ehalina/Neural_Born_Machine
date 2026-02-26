#!/bin/bash
cd "$(dirname "$0")"
# Сначала пробуем Flask (меньше зависимостей)
if python3 -c "import flask" 2>/dev/null; then
  echo "Запуск чата (Flask). Открой в браузере: http://127.0.0.1:5000"
  exec python3 app_chat_flask.py
fi
# Иначе Gradio
for py in python3 /Library/Developer/CommandLineTools/usr/bin/python3; do
  if "$py" -c "import gradio" 2>/dev/null; then
    echo "Запуск чата (Gradio). Открой: http://127.0.0.1:7860"
    exec "$py" app_chat.py
  fi
done
echo "Установи Flask: python3 -m pip install --user flask"
exit 1
