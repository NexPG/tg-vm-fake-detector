# tg-vm-fake-detector

Детектор фейковых новостей для Telegram. Принимает **текст, голосовое
сообщение или картинку** на русском или английском, распознаёт речь (Vosk),
описывает изображение vision-моделью OpenCode, отсекает политику и религию
гейтом и классифицирует текст как **фейк** или **правду**.

Модель — `FacebookAI/xlm-roberta-base`: она обрабатывает русский и
английский **напрямую**, без переводчика. Вход нормализуется (нижний
регистр, без пунктуации), поэтому регистр и пунктуация на вердикт не влияют.

## 📦 Финальный датасет v8

| Параметр | Значение |
|---|---:|
| Всего | **106 167** |
| Train | 84 933 |
| Валидация (grouped holdout, 15 % train) | 12 134 |
| Test | 21 234 |
| Пересечение train/test | **0** |
| Русский / английский | 36 335 / 69 832 |
| Правда / фейк | 63 700 / 42 467 |

Валидация — групповой holdout внутри train, одинаковый для всех моделей.
Тест открывается один раз.

### Источники

| Источник | Язык | Класс | Объём |
|---|---|---|---:|
| Taiga: Lenta, KP, Fontanka, nplus1 | ru | правда | 18 524 |
| Panorama (sitemap crawl) | ru | фейк | 10 267 |
| Danya | ru | правда/фейк | 1 768 / 91 |
| Синтетика (`synthetic_llm` + `synthetic`) | ru | фейк | 5 085 + 600 |
| ISOT (Fake/True) | en | фейк/правда | 7 457 / 4 946 |
| FakeNewsNet (gossipcop, politifact) | en | фейк/правда | 5 104 / 9 661 |
| Gonzalo fake_news | en | фейк/правда | 11 057 / 8 145 |
| AG News (sports/business/tech) | en | правда | 18 433 |
| LIAR | en | фейк/правда | 2 806 / 2 223 |

- Машинных переводов нет: `onion`, `gossipcop`, `pubhealth` из старого
  корпуса исключены.
- Политика и религия удалены гейтом `apanc/russian-sensitive-topics`
  (порог 0.5).
- Дедупликация по нормализованному тексту; классические модели — по
  лемматизированному `text_clean`.
- Синтетика: 5 150 сгенерировано, 51 почти-дубликат удалён, 5 085 после
  гейта (`synthetic_llm`) + 600 ранних синтетических фейков (`synthetic`);
  всего 5 685 — ~13,4 % класса «фейк».

Подробное описание датасета, схема CSV, полные таблицы источников и
ограничения — [`docs/DATASET.md`](docs/DATASET.md).

```bash
python scripts/generate_synthetic_v2.py --count 5000 --batch 50 --concurrency 10
python scripts/check_synthetic.py
python scripts/build_multilingual_dataset.py --out-dir data/prepared_datasets/v8 --ratio 1.5
```

## 🤖 Все обученные модели и метрики

На одном тесте v8 (21 234 примера) оценены все модели, для которых сохранены
отчёты: 3 обязательные модели из ТЗ и дополнительные классические модели,
обученные на том же train и той же валидации.

| Модель | Семейство | Accuracy | Macro-F1 | Weighted-F1 | Precision (fake) | Recall (fake) | F1 (fake) | PR-AUC (fake) | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XLM-R** | трансформер | **0.9087** | **0.9048** | **0.9087** | **0.8888** | **0.8823** | **0.8855** | **0.9612** | **0.9710** |
| GRU | PyTorch | 0.8852 | 0.8787 | 0.8843 | 0.8859 | 0.8183 | 0.8508 | 0.9403 | 0.9528 |
| LinearSVC | классика | 0.8786 | 0.8725 | 0.8781 | 0.8653 | 0.8249 | 0.8446 | 0.9291 | 0.9473 |
| LogisticRegression | классика | 0.8773 | 0.8711 | 0.8767 | 0.8644 | 0.8222 | 0.8428 | 0.9290 | 0.9469 |
| SGDClassifier | классика | 0.8652 | 0.8586 | 0.8647 | 0.8454 | 0.8113 | 0.8280 | 0.9140 | 0.9379 |
| ComplementNB | классика | 0.8446 | 0.8382 | 0.8446 | 0.8048 | 0.8073 | 0.8060 | 0.9046 | 0.9269 |

PR-AUC считается для положительного класса **fake**. Все метрики:
[`reports/v8_all_models.md`](reports/v8_all_models.md),
[`reports/v8_all_models.json`](reports/v8_all_models.json).

XLM-R отдельно на русском подмножестве теста (n = 7 267): accuracy **0.9125**,
macro-F1 **0.9110**, weighted-F1 **0.9124**, precision(fake) **0.9104**,
recall(fake) **0.8894**, F1(fake) **0.8997**, PR-AUC **0.9674**,
ROC-AUC **0.9703**.

![Сравнение метрик всех моделей](reports/model_comparison_v8.png)

![Матрицы ошибок всех моделей](reports/confusion_matrices_v8.png)

Выбор для бота — по валидации и F1(fake): XLM-R выигрывает по всем метрикам.
Порог **0.591** выбран по F1(fake); `lr=3e-5`, `weight_decay=0.05` —
победитель halving-поиска (6 конфигов → топ-2 → финал). Порог остальных
моделей также выбран по F1(fake) на валидации.

### Матрицы ошибок (строки — истина, столбцы — прогноз)

**XLM-R**

| | pred real | pred fake |
|---|---:|---:|
| **true real** | 11 802 | 938 |
| **true fake** | 1 000 | 7 494 |

**GRU**

| | pred real | pred fake |
|---|---:|---:|
| **true real** | 11 845 | 895 |
| **true fake** | 1 543 | 6 951 |

**LinearSVC**

| | pred real | pred fake |
|---|---:|---:|
| **true real** | 11 649 | 1 091 |
| **true fake** | 1 487 | 7 007 |

**LogisticRegression**

| | pred real | pred fake |
|---|---:|---:|
| **true real** | 11 644 | 1 096 |
| **true fake** | 1 510 | 6 984 |

**SGDClassifier**

| | pred real | pred fake |
|---|---:|---:|
| **true real** | 11 480 | 1 260 |
| **true fake** | 1 603 | 6 891 |

**ComplementNB**

| | pred real | pred fake |
|---|---:|---:|
| **true real** | 11 077 | 1 663 |
| **true fake** | 1 637 | 6 857 |

**XLM-R (RU, n = 7 267)**

| | pred real | pred fake |
|---|---:|---:|
| **true real** | 3 777 | 281 |
| **true fake** | 355 | 2 854 |

Матрицы ошибок классических моделей восстановлены из precision/recall на
известном тесте v8 и совпадают с сохранёнными матрицами для LinearSVC, GRU и
XLM-R.

## 🔍 Разбор ошибок

| Тип | Текст | Истина | Прогноз | Скор | Причина |
|---|---|---|---:|---:|---|
| FP | «Rapper Drake gives away US $1 million on set of God’s Plan video» | правда | фейк | 0.973 | новость в стиле сплетни, похожа на фейк |
| FP | «Спектакль «Флатландия» вдохновил инженера на создание «гаптического сэндвича» для слепых» | правда | фейк | 0.973 | необычная лексика, звучит абсурдно |
| FN | «Нейросеть вылечили от психического заболевания» | фейк | правда | 0.070 | абсурд подан в правдоподобном научном стиле |
| FN | «В Мурманске похищено несколько тысяч кубометров вакуума» | фейк | правда | 0.071 | сатира без явных маркеров, похожа на новость |

Ошибки концентрируются на границе «необычная, но реальная новость» и
«абсурд в правдоподобном стиле». Поэтому в проде есть флаг `uncertain` для
пограничных вердиктов.

## 🎯 Дополнительные проверки

- **OOD-проба** (12 абсурдов + 12 фактов): accuracy **0.708**, абсурдов в
  «правде» — 5 из 12.
- **FactButcher** (341 проверенное утверждение): accuracy **0.434** — модель
  оценивает правдоподобность формулировки, а не проверяет факты.
- **Регистр и пунктуация**: инвариантность по построению (нормализация
  входа), дельта 0.

Живые примеры:

| Текст | Вердикт | P(fake) |
|---|---|---:|
| «Инопланетяне приземлились в центре Москвы» | фейк | 0.918 |
| «В Москве открыли станцию метро до Луны» | фейк | 0.900 |
| «Учёные выяснили, что кофе заменяет сон» | фейк | 0.975 |
| «У машины 4 колеса» | правда | 0.091 |

## 🎙 Распознавание речи

Две модели Vosk (русская и английская, ONNX, `sherpa-onnx`); язык выбирается
по уверенности распознавателей. Декодирование OGG/Opus через PyAV, внешний
ffmpeg не нужен. Демо: `demo/asr_fake.mp3`, `demo/asr_real.mp3`,
`demo/asr_en.mp3` и `.txt` с расшифровками.

```bash
python scripts/transcribe.py demo/asr_fake.mp3
```

## 🤖 Бот и сервер

### Схема обработки запроса

```mermaid
flowchart TD
    U["Пользователь в Telegram"] -->|"Текст"| B["Бот (aiogram)"]
    U -->|"Голосовое (OGG/Opus)"| B
    U -->|"Фото"| B
    B -->|"POST /classify"| S["Сервер FastAPI"]

    S -->|"Текст"| T["Текст для проверки"]
    S -->|"Голосовое"| ASR["Vosk ASR<br/>RU / EN"]
    ASR -->|"расшифровка"| T
    ASR -.->|"«Я услышал: …»<br/>EN-расшифровка → перевод RU<br/>только для показа"| U
    S -->|"Фото"| VIS["OpenCode vision<br/>описание изображения"]
    VIS -->|"описание"| T
    VIS -.->|"«Я вижу тут: …»"| U

    T --> L{"Проверка языка:<br/>ru или en?"}
    L -->|"другой язык"| LANG_ERR["«Поддерживаются только<br/>русский и английский.»"]
    L -->|"ru / en"| GATE{"Антиполитика-гейт<br/>apanc/russian-sensitive-topics<br/>политика / религия?<br/>порог 0.25"}

    GATE -->|"да: politics или religion"| BLOCK["«Эту тему не обсуждаем.»"]
    GATE -->|"нет: тема чистая"| MODEL["XLM-R классификатор<br/>FacebookAI/xlm-roberta-base<br/>класс + P(fake) + уверенность"]

    MODEL -->|"класс и P(fake)"| ANSWER["Ответ бота:<br/>«С вероятностью N я чувствую,<br/>что это фейк/правда!»<br/>P(фейк): …"]
    ANSWER --> CARD["Картинка FAKE! / TRUE!<br/>+ «вердикт пограничный»<br/>если uncertain"]
    CARD --> U
    LANG_ERR --> U
    BLOCK --> U

    classDef model fill:#d0ebff,stroke:#1971c2,color:#000
    classDef gate fill:#ffe8cc,stroke:#d9480f,color:#000
    classDef stop fill:#ffc9c9,stroke:#c92a2a,color:#000
    class MODEL model
    class GATE gate
    class LANG_ERR,BLOCK stop
```

Коротко: текст/ГС/картинка превращаются в текст (ГС — через Vosk, картинка —
через OpenCode vision), затем проверяется язык, антиполитика-гейт отсекает
`politics` и `religion`, а чистый текст уходит в XLM-R; бот возвращает
вердикт с вероятностью и картинку `FAKE!` или `TRUE!`.

- **Языки** — русский и английский; XLM-R обрабатывает оба напрямую,
  остальные отклоняются.
- **Изображения** — OpenCode vision описывает картинку простыми словами
  (без «очевидцев»), описание приходит отдельным сообщением
  «Я вижу тут: …» и классифицируется той же моделью.
- **Голосовые** — Vosk расшифровывает речь; бот присылает
  «Я услышал: …» (английская расшифровка переводится на русский для
  показа), затем вердикт и картинку FAKE!/TRUE!.
- **Гейт** — `apanc/russian-sensitive-topics`, блокирует `politics` и
  `religion` (порог 0.25).
- **Сервер** — FastAPI: `/classify` (text/audio/image), `/health`.
- **Бот** — aiogram: на `/start` рассказывает про шестое чувство, после
  проверки пишет «С вероятностью N я чувствую, что это фейк/правда!» и
  присылает картинку `FAKE!` или `TRUE!`; для пограничных случаев
  добавляет «вердикт пограничный».

## 🚀 Запуск

```bash
cp .env.example .env          # вписать BOT_TOKEN и OPENCODE_API_KEY
poetry install --extras "ml serve bot asr"
python scripts/download_vosk.py
python -m uvicorn fake_detector.server.app:app --host 127.0.0.1 --port 8000
python -m fake_detector.bot.main
```

Обучение и оценка:

```bash
python scripts/build_multilingual_dataset.py --out-dir data/prepared_datasets/v8 --ratio 1.5
python scripts/train_transformer.py \
  --model FacebookAI/xlm-roberta-base \
  --train-path data/prepared_datasets/v8/train.csv \
  --test-path data/prepared_datasets/v8/test.csv \
  --normalize-format --halving-search --select-metric f1_fake \
  --epochs 2 --lr 2e-5 \
  --out artifacts/transformer_v8_xlmr_2.0.0 \
  --report reports/v8_xlmr_metrics.json
python scripts/evaluate_v2_classic.py --train data/prepared_datasets/v8/train.csv --test data/prepared_datasets/v8/test.csv --out reports/v8_classic_metrics.json
python scripts/train_v2_gru.py --train data/prepared_datasets/v8/train.csv --test data/prepared_datasets/v8/test.csv --out reports/v8_gru_metrics.json
python scripts/evaluate_ru_subset.py
python scripts/evaluate_ood_probe.py
python scripts/evaluate_factbutcher.py
python scripts/render_all_models_v8.py
```

## 📓 Ноутбук для Colab

[`code/final_project.ipynb`](code/final_project.ipynb) — воспроизводимый
ноутбук, который **заново обучает все модели прямо в Colab** и проверяет
метрики на тесте v8:

- первая ячейка клонирует репозиторий `final-project` (или находит локальную
  копию), скачивает датасеты `data/prepared_datasets/v8/train.csv` и
  `test.csv` из GitHub и доустанавливает недостающие зависимости;
- ноутбук проверяет размеры/классы/языки/пересечение train-test по датасету и
  сверяет их с `reports/v8_dataset_stats.json`;
- затем заново обучает на `train.csv` и оценивает на `test.csv`:
  классику (LinearSVC, LogisticRegression, SGDClassifier, ComplementNB),
  GRU (PyTorch) и XLM-R (`FacebookAI/xlm-roberta-base`, все веса);
- свежие отчёты пишутся в `reports/retrained/`, модель XLM-R — в
  `artifacts/colab_transformer_v8_xlmr/`; эталонные отчёты из `reports/`
  остаются для сравнения;
- в конце выводятся таблица метрик, сравнение с эталоном, графики и все
  матрицы ошибок.

Для запуска нужен Colab с GPU: *Runtime → Change runtime type → T4 GPU*.
Полное обучение занимает десятки минут; базовые веса
`FacebookAI/xlm-roberta-base` (~1.1 ГБ) скачиваются с Hugging Face при старте
обучения XLM-R. Флаг `RUN_TRAINING = True` включает переобучение.

**Подбора гиперпараметров в финальном ноутбуке нет:** все финальные
гиперпараметры и пороги зафиксированы в
[`configs/final_v8.json`](configs/final_v8.json) (история подбора сохранена в
`configs/model_selection.json`, отчётах и документации). Ноутбук только
обучает модели с этими значениями на полном `train.csv`.

## ⚙️ Переменные окружения

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `BOT_TOKEN` | — | токен Telegram-бота |
| `OPENCODE_API_KEY` | — | ключ OpenCode для vision |
| `OPENCODE_BASE_URL` | `https://opencode.ai/inference/go/v1` | API OpenCode Go |
| `OPENCODE_VISION_MODEL` | `hy4-flash` | vision-модель |
| `FAKE_DETECTOR_SERVER_URL` | `http://127.0.0.1:8000` | адрес сервера |
| `FAKE_DETECTOR_MODEL_KIND` | `transformer` | `transformer` или `svc` |
| `FAKE_DETECTOR_TRANSFORMER_DIR` | `artifacts/transformer_v8_xlmr_2.0.0` | каталог модели |
| `FAKE_DETECTOR_NORMALIZE` | `1` | нормализация входа |
| `FAKE_DETECTOR_IMAGE_MODEL` | `same` | классификатор описаний картинок |
| `FAKE_DETECTOR_GATE` | `1` | `0` — отключить гейт |
| `FAKE_DETECTOR_ASR` | `1` | `0` — отключить ASR |
| `FAKE_DETECTOR_ASR_EN_DIR` | `models/vosk/vosk-model-small-en` | английская ASR |
| `FAKE_DETECTOR_VISION` | `1` | `0` — отключить vision |
| `FAKE_DETECTOR_TRANSLATE_TRANSCRIPT` | `1` | перевод английской расшифровки ГС для показа |

## 📁 Структура

```text
src/fake_detector/
├── data/            # очистка, сборка, split
├── features/        # TF-IDF
├── models/          # SVC, GRU, XLM-R, метрики, пороги
├── audio/asr.py     # Vosk RU/EN + PyAV
├── gate.py          # гейт чувствительных тем
├── language.py      # определение языка (ru/en)
├── vision.py        # описание картинок через OpenCode
├── service.py       # язык → гейт → классификатор
├── server/app.py    # FastAPI
└── bot/main.py      # aiogram

scripts/             # сборка данных, обучение, оценка, ASR
docs/                # report, model_card, EXPLANATION, DEVLOG, SYNTHETIC
artifacts/           # модели (в git не входят)
reports/             # метрики, матрицы, ошибки
demo/                # аудио, расшифровки, картинка
```

## 📚 Документация

| Файл | О чём |
|---|---|
| [`code/final_project.ipynb`](code/final_project.ipynb) | ноутбук для Colab: загрузка датасетов и проверка метрик |
| [`docs/DATASET.md`](docs/DATASET.md) | карточка датасета v8: источники, схема, сплиты, ограничения |
| [`docs/report.md`](docs/report.md) | отчёт: данные, обработка, метрики, ошибки |
| [`docs/model_card.md`](docs/model_card.md) | карточка модели |
| [`docs/EXPLANATION.md`](docs/EXPLANATION.md) | разбор по пунктам ТЗ |
| [`docs/SYNTHETIC.md`](docs/SYNTHETIC.md) | методика синтетики |
| [`docs/DEVLOG.md`](docs/DEVLOG.md) | дневник разработки |
| [`docs/Model_BPMN.md`](docs/Model_BPMN.md) | схема процесса |
| [`docs/Model_retrain_BPMN.md`](docs/Model_retrain_BPMN.md) | регламент переобучения |

## ⚠️ Ограничения

- Модель оценивает **правдоподобность формулировки**, а не факты: на
  FactButcher accuracy 0.434.
- Абсурд в правдоподобном научном стиле может пройти как «правда»
  (см. разбор ошибок).
- Политика и религия на входе блокируются гейтом.
- Короткие утверждения вне новостного домена («У машины 4 колеса») — вне
  распределения, хотя модель теперь отвечает верно.
