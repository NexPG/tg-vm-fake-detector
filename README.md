# tg-vm-fake-detector

Бинарный классификатор текста: **абсурдный фейк (1) или правда (0)**.
Русский и английский языки, ML-подход на TF-IDF + LinearSVC.

---

## 📊 Результат на отложенной тестовой выборке

| Метрика | Значение |
|---|---|
| Accuracy | **0.751** (95 % ДИ `[0.744, 0.758]`) |
| Macro F1 | **0.744** |
| Precision / Recall / F1 (фейк) | 0.731 / 0.676 / 0.702 |
| Precision / Recall / F1 (правда) | 0.765 / 0.809 / 0.786 |
| Размер выборки | 13 580 примеров |

Подробный разбор, включая провалы по доменам, — в [`model_card.md`](model_card.md).

---

## 🚀 Быстрый старт

```bash
# 1. Установить зависимости
poetry install

# 2. Обучить модель (≈ 4 минуты на CPU)
poetry run python -m fake_detector.cli train --version 1.0.0

# 3. Выкатить в production
poetry run python -m fake_detector.cli registry promote 1.0.0

# 4. Классифицировать текст
poetry run python -m fake_detector.cli predict "Учёные изобрели таблетку от сарказма"
```

Тяжёлые зависимости для подготовки датасета (перевод, NLI-фильтрация):

```bash
poetry install --with dataset
```

---

## 📁 Структура проекта

```
.
├── src/fake_detector/          # Основной пакет
│   ├── config.py               #   Все пути и гиперпараметры в одном месте
│   ├── data/
│   │   ├── cleaning.py         #   Очистка текста, лемматизация, стоп-слова
│   │   └── datasets.py         #   Чтение сырых данных, сборка, разбиение
│   ├── features/
│   │   └── vectorizer.py       #   TF-IDF: словные + символьные n-граммы
│   ├── models/
│   │   ├── estimator.py        #   Фабрика моделей, получение скоров
│   │   ├── thresholds.py       #   Подбор порога классификации
│   │   ├── evaluate.py         #   Метрики, ДИ Уилсона, отчёт по доменам
│   │   └── predictor.py        #   Инференс: сохранение, загрузка, explain
│   ├── pipeline.py             # Сквозной пайплайн обучения
│   ├── registry.py             # Версионирование моделей
│   └── cli.py                  # Командный интерфейс
│
├── tests/                      # 77 тестов (pytest)
├── code/                       # Исходные ноутбуки (EDA, trainer)
├── data/
│   ├── raw_datasets/           #   Сырые выгрузки (в git не попадают)
│   └── prepared_datasets/      #   final_train.csv, final_test.csv
├── artifacts/                  # Обученные модели и метаданные
│
├── pyproject.toml              # Poetry + настройки ruff/black/pytest
├── .pre-commit-config.yaml     # Хуки качества кода
├── .gitignore                  # Что не коммитить и почему
├── .gitattributes              # Единые переводы строк
│
├── model_card.md               # Model Card по шаблону Google
├── Model_BPMN.md               # Место модели в процессе
├── Model_retrain_BPMN.md       # Процесс переобучения
└── EXPLANATION.md              # Разбор заданий для защиты
```

---

## 🛠 Команды

```bash
# Обучение
python -m fake_detector.cli train --version 1.1.0
python -m fake_detector.cli train --model cnb --version cnb-1.0.0
python -m fake_detector.cli train --promote          # сразу в production

# Инференс
python -m fake_detector.cli predict "текст новости"
python -m fake_detector.cli predict --file news.txt
python -m fake_detector.cli predict --json "текст"
python -m fake_detector.cli predict --explain "текст"  # вклад признаков

# Сравнение моделей на одинаковых данных
python -m fake_detector.cli benchmark --models svm cnb lr sgd

# Управление версиями
python -m fake_detector.cli registry list
python -m fake_detector.cli registry promote 1.1.0
python -m fake_detector.cli registry rollback
```

---

## ✅ Качество кода

```bash
# Линтинг и форматирование
ruff check .
black .

# Тесты
pytest -q
pytest -m "not slow"      # только быстрые тесты

# Хуки (устанавливаются один раз)
pre-commit install
pre-commit run --all-files
```

---

## 📚 Документация

| Файл | О чём |
|---|---|
| [`model_card.md`](model_card.md) | Назначение, данные, метрики, ограничения модели |
| [`Model_BPMN.md`](Model_BPMN.md) | Где модель стоит в процессе модерации новостей |
| [`Model_retrain_BPMN.md`](Model_retrain_BPMN.md) | Триггеры, обучение, проверка, деплой, откат |
| [`EXPLANATION.md`](EXPLANATION.md) | Разбор каждого задания: что, зачем и как работает |

---

## 📓 Исходные ноутбуки

| Ноутбук | Содержание |
|---|---|
| `code/EDA_ru.ipynb` | Сборка русской части датасета (5 источников) |
| `code/EDA_en.ipynb` | Сборка английской части датасета (4 источника) |
| `code/prepare_full_dataset.ipynb` | Перевод EN→RU, фильтрация тем, стратифицированное разбиение |
| `code/trainer.ipynb` | Сравнение 5 моделей, подбор гиперпараметров, ансамбль |
| `code/final_model.ipynb` | **Финальная модель**: LinearSVC + подбор порога + метрики |
