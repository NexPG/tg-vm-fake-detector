# tg-vm-fake-detector

Детектор фейковых новостей для Telegram. Принимает **текст или голосовое
сообщение** на русском или английском, распознаёт речь, переводит английский
на русский, отсекает политику и религию готовым гейтом и классифицирует
текст как **фейк** или **правду**.

В проекте три модели:

| Семейство | Модель | Признаки |
|---|---|---|
| Классическая | TF-IDF + `LinearSVC` | слова 1–2 + символы 3–5 |
| Нейросеть (PyTorch) | GRU | обучаемые эмбеддинги, 64 токена |
| Трансформер | `DeepPavlov/rubert-base-cased` | дообучение всех весов |

## 📊 Результаты на отложенном тесте

| Модель | Accuracy | Macro-F1 | Weighted-F1 | PR-AUC (fake) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| LinearSVC | 0.7517 | 0.7423 | 0.7494 | 0.7680 | 0.8254 |
| GRU | 0.7276 | 0.7169 | 0.7249 | 0.7403 | 0.7980 |
| RuBERT | 0.8363 | 0.8333 | 0.8365 | 0.8895 | 0.9166 |

Метрики: accuracy, macro-F1, weighted-F1, PR-AUC (положительный класс —
`fake`), ROC-AUC. Тест — 13 401 пример, пересечение `text_clean` с train — 0.

## 🧭 Как устроена система

```text
Telegram: текст или голосовое
        │
        ▼
[бот aiogram] ──HTTP──► [сервер FastAPI]
                              │
                    голосовое → ASR (Vosk RU/EN)
                              │
                    язык: русский или английский?
                       ├── другой → «только ru/en»
                       └── en → перевод EN→RU
                              │
                    gate: политика / религия?
                       ├── да  → «тему не обсуждаем»
                       └── нет → классификатор
                              │
                    класс + уверенность
```

- **Языки** — русский и английский. Английский переводится моделью
  `Helsinki-NLP/opus-mt-en-ru` — той же, которой переводили датасет.
  Остальные языки отклоняются.
- **ASR** — две модели Vosk (русская и английская, ONNX, `sherpa-onnx`);
  язык речи выбирается по уверенности распознавателей. Декодирование
  OGG/Opus через PyAV, внешний ffmpeg не нужен.
- **Гейт** — готовая модель `apanc/russian-sensitive-topics`; блокирует
  `politics` и `religion` (порог 0.25). Работает только в проде, в обучении
  не участвует.
- **Классификатор для бота** — **RuBERT** (выбран по валидации);
  сравнение всех трёх моделей — на одном тесте.

## 🚀 Быстрый старт

```bash
# 1. Зависимости
poetry install --extras "ml serve bot asr translate"

# 2. Модель распознавания речи
python scripts/download_vosk.py

# 3. Обучение и сравнение (по желанию; артефакты уже в репозитории)
python scripts/train_transformer.py --search
python scripts/evaluate_all.py

# 4. Сервер
python -m uvicorn fake_detector.server.app:app --host 127.0.0.1 --port 8000

# 5. Бот (в отдельном терминале; токен — у @BotFather)
BOT_TOKEN=... FAKE_DETECTOR_SERVER_URL=http://127.0.0.1:8000 \
  python -m fake_detector.bot.main
```

Windows (PowerShell):

```powershell
$env:BOT_TOKEN = "..."
$env:FAKE_DETECTOR_SERVER_URL = "http://127.0.0.1:8000"
python -m fake_detector.bot.main
```

Переменные окружения сервера:

| Переменная | Значение по умолчанию | Что делает |
|---|---|---|
| `FAKE_DETECTOR_MODEL_KIND` | `transformer` | `transformer` или `svc` |
| `FAKE_DETECTOR_TRANSFORMER_DIR` | `artifacts/transformer_rubert_2.0.0` | каталог RuBERT |
| `FAKE_DETECTOR_GATE` | `1` | `0` — отключить гейт |
| `FAKE_DETECTOR_ASR` | `1` | `0` — отключить ASR |
| `FAKE_DETECTOR_ASR_EN_DIR` | `models/vosk/vosk-model-small-en` | английская ASR-модель |
| `FAKE_DETECTOR_TRANSLATOR` | `1` | `0` — отключить перевод EN→RU |
| `FAKE_DETECTOR_TRANSLATOR_DEVICE` | `cpu` | устройство переводчика |
| `FAKE_DETECTOR_GATE_DEVICE` | `cpu` | устройство гейта |

## 📁 Структура

```text
.
├── src/fake_detector/
│   ├── config.py               # пути, гиперпараметры, пороги
│   ├── data/                   # очистка, сборка, grouped split
│   ├── features/               # TF-IDF
│   ├── models/
│   │   ├── estimator.py        # фабрика sklearn-моделей
│   │   ├── neural.py           # CNN и GRU на PyTorch
│   │   ├── transformer.py      # дообучение RuBERT
│   │   ├── evaluate.py         # метрики, ДИ, отчёт по доменам
│   │   └── predictor.py        # инференс SVC
│   ├── audio/asr.py            # Vosk RU/EN + PyAV
│   ├── gate.py                 # гейт чувствительных тем
│   ├── language.py             # язык текста и перевод EN→RU
│   ├── service.py              # язык → гейт → классификатор
│   ├── server/app.py           # FastAPI
│   ├── bot/main.py             # aiogram
│   ├── pipeline.py             # обучение SVC
│   ├── registry.py             # версии моделей
│   └── cli.py                  # командный интерфейс
│
├── scripts/                    # обучение, оценка, ASR, загрузка модели
├── code/                       # ноутбуки с выводами
├── data/prepared_datasets/     # final_train.csv / final_test.csv
├── configs/                    # model_selection.json, карта тем гейта
├── artifacts/                  # SVC-артефакт, production.json
├── reports/                    # метрики и примеры ошибок
├── demo/                       # аудио и расшифровки для ASR
├── models/                     # Vosk и RuBERT (в git не попадают)
├── tests/                      # pytest
├── Model_BPMN.md               # место модели в процессе
├── Model_retrain_BPMN.md       # регламент переобучения
├── model_card.md               # карточка модели
├── EXPLANATION.md              # отчёт по ТЗ
├── CONTRIBUTING.md             # соглашения о коммитах
└── README.md
```

## 📦 Данные

- `final_train.csv` — 53 603 строки, `final_test.csv` — 13 401.
- Разбиение групповое: `StratifiedGroupKFold` по стратам `label × source`,
  группы `text_clean`; пересечение train/test — **0**.
- Валидация — групповые фолды внутри train; тест открывается один раз.
- Политика и религия в данных **не вырезались** — их отсекает гейт в проде.

## 🛠 Команды

```bash
# Классический пайплайн
python -m fake_detector.cli train --version 2.0.0
python -m fake_detector.cli predict "Учёные изобрели таблетку от сарказма"

# Сравнение трёх моделей на тесте
python scripts/evaluate_all.py

# Распознавание речи
python scripts/transcribe.py demo/asr_fake.mp3

# Тесты и линтеры
pytest -q
ruff check .
black .
```

## 🖥 ROCm

Проект проверен на `torch 2.9.1+rocm7.2.1` (AMD Radeon RX 9070, 16 ГБ).

- RuBERT обучается с `attn_implementation="eager"`: на ROCm это стабильнее
  SDPA.
- Для GRU отключается MIOpen (`configure_accelerator("rnn")`), иначе
  встречается `miopenStatusUnknownError`.
- Если конкретная операция не поддерживается на вашей карте, запускайте
  модель на CPU: `FAKE_DETECTOR_GATE_DEVICE=cpu` для гейта, а для
  классификатора — `device="cpu"` в конфиге.

## 📚 Документация

| Файл | О чём |
|---|---|
| [`model_card.md`](model_card.md) | назначение, данные, метрики, ограничения |
| [`EXPLANATION.md`](EXPLANATION.md) | разбор ТЗ: данные, модели, ASR, бот |
| [`Model_BPMN.md`](Model_BPMN.md) | место модели в процессе |
| [`Model_retrain_BPMN.md`](Model_retrain_BPMN.md) | триггеры и регламент переобучения |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Conventional Commits на английском |
| [`demo/README.md`](demo/README.md) | аудио и расшифровки для ASR |

## 📓 Ноутбуки

| Ноутбук | Содержание |
|---|---|
| `code/final_project.ipynb` | итог: данные, три модели, метрики, ошибки, ASR |
| `code/prepare_full_dataset.ipynb` | сборка корпуса, дедупликация, split |
| `code/trainer.ipynb` | историческое сравнение моделей на OOF |
| `code/final_model.ipynb` | историческая оценка ансамбля SVC+GRU |
| `code/EDA_ru.ipynb`, `code/EDA_en.ipynb` | EDA источников (исторические) |
