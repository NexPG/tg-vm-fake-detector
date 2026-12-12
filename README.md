# tg-vm-fake-detector

Бинарный классификатор текста: **абсурдный фейк (1) или правда (0)**.
Русский и английский языки. Финальная конфигурация — взвешенный ансамбль
TF-IDF + `LinearSVC` (0.85) и `GRU` (0.15); production-артефакт — `LinearSVC`.

---

## 📊 Результат на отложенной тестовой выборке

| Метрика | Значение |
|---|---|
| Accuracy | **0.752** (95 % ДИ `[0.744, 0.759]`) |
| Macro F1 | **0.746** |
| Precision / Recall / F1 (фейк) | 0.715 / 0.698 / 0.706 |
| Precision / Recall / F1 (правда) | 0.778 / 0.792 / 0.785 |
| Размер выборки | 13 401 пример |
| Пересечение `text_clean` train/test | **0** (в v1.0.0 было 276) |

Оценка честная: дубли удалены из всего корпуса, разбиение групповое
(`StratifiedGroupKFold` по стратам `label × source`, группы `text_clean`),
порог и веса ансамбля выбраны на OOF, тест открывался один раз.

Подробный разбор, включая провалы по доменам, — в [`model_card.md`](model_card.md).

---

## 🚀 Быстрый старт

```bash
# 1. Установить зависимости
poetry install

# 2. Обучить модель (≈ 4 минуты на CPU)
poetry run python -m fake_detector.cli train --version 2.0.0

# 3. Выкатить в production
poetry run python -m fake_detector.cli registry promote 2.0.0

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
│   │   ├── neural.py           #   CNN и GRU для сравнения и ансамбля
│   │   ├── thresholds.py       #   Подбор порога классификации
│   │   ├── evaluate.py         #   Метрики, ДИ Уилсона, отчёт по доменам
│   │   └── predictor.py        #   Инференс: сохранение, загрузка, explain
│   ├── pipeline.py             # Сквозной пайплайн обучения
│   ├── registry.py             # Версионирование моделей
│   └── cli.py                  # Командный интерфейс
│
├── tests/                      # 79 тестов (pytest)
├── code/                       # Исходные ноутбуки (EDA, trainer)
├── data/
│   ├── raw_datasets/           #   Сырые выгрузки (в git не попадают)
│   └── prepared_datasets/      #   full_dataset.csv → дедупликация → final_*
├── artifacts/                  # Обученные модели и метаданные
├── configs/                    # model_selection.json — выбор модели и весов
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
python -m fake_detector.cli train --version 2.0.0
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
python -m fake_detector.cli registry promote 2.0.0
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

## 🤝 Соглашения о коммитах

Сообщения коммитов — только на английском и в формате
[Conventional Commits](https://www.conventionalcommits.org/ru/v1.0.0/):
`<type>(<scope>): <description>`. Полные правила и примеры —
в [`CONTRIBUTING.md`](CONTRIBUTING.md).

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
| `code/EDA_ru.ipynb` | Исторический EDA русской части (нужны утраченные сырые файлы) |
| `code/EDA_en.ipynb` | Исторический EDA английской части (нужны утраченные сырые файлы) |
| `code/prepare_full_dataset.ipynb` | **Данные**: сборка полного корпуса, качество, дедупликация, групповой split |
| `code/trainer.ipynb` | Сравнение 6 моделей (4 линейные + CNN + GRU), подбор гиперпараметров, ансамбль |
| `code/final_model.ipynb` | **Финальная модель**: проверка утечки, метрики, матрица ошибок, разбор ошибок |

Порядок запуска: `prepare_full_dataset.ipynb` → `trainer.ipynb` → `final_model.ipynb`.
