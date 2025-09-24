#!/bin/bash

set -e

# --- 0. ПРОВЕРКА ВЕРСИИ PYTHON ---
REQUIRED_PYTHON_MAJOR=3
REQUIRED_PYTHON_MINOR=9 # Укажите здесь вашу минорную версию (9, 10, 11...)

# Получаем текущую версию Python
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)

echo "--- Проверка версии Python ---"
echo "Найдена версия: $PYTHON_VERSION"
echo "Требуется: $REQUIRED_PYTHON_MAJOR.$REQUIRED_PYTHON_MINOR"

if [ "$PYTHON_MAJOR" -ne "$REQUIRED_PYTHON_MAJOR" ] || [ "$PYTHON_MINOR" -lt "$REQUIRED_PYTHON_MINOR" ]; then
    echo "❌ ОШИБКА: Несовместимая версия Python."
    echo "Пожалуйста, используйте Python $REQUIRED_PYTHON_MAJOR.$REQUIRED_PYTHON_MINOR или новее."
    exit 1
fi


EVAL_ENV_DIR="env_for_eval"

# Проверяем, существует ли папка с окружением
if [ ! -d "$EVAL_ENV_DIR" ]; then
    echo "--- Создание виртуального окружения для оценки в '$EVAL_ENV_DIR'... ---"
    python3 -m venv "$EVAL_ENV_DIR"
fi

# Активируем окружение
source "${EVAL_ENV_DIR}/bin/activate"

echo "\n--- Установка/обновление зависимостей для оценки из requirements-eval.txt... ---"
pip install -r requirements-eval.txt

echo "--- Окружение для оценки готово. ---"

# --- 2. Запуск Оценки (ваш код отсюда и ниже остается прежним) ---

echo "\n===== Запуск EAI Evaluation ====="

RESULTS_ROOT_DIR="./results"

# --- Goal Interpretation ---
echo "\n--- Оценка: Goal Interpretation ---"
eai-eval \
    --module goal_interpretation \
    --llm-response-path "${RESULTS_ROOT_DIR}/virtualhome/goal_interpretation/" \
    --agent-name "my_agent_few_shot"

# ... (и так далее для всех ваших файлов)

echo "\n===== Оценка Завершена ====="

# Деактивируем окружение в конце
deactivate