# tg-vm-fake-detector

Детектор фейковых новостей для Telegram. Принимает **текст, голосовое
сообщение или картинку** на русском или английском, распознаёт речь,
описывает изображение vision-моделью OpenCode, переводит английский на
русский, отсекает политику и религию готовым гейтом и классифицирует текст
как **фейк** или **правду**.

В проекте три модели:

| Семейство | Модель | Признаки |
|---|---|---|
| Классическая | TF-IDF + `LinearSVC` | слова 1–2 + символы 3–5 |
| Нейросеть (PyTorch) | GRU | обучаемые эмбеддинги, 64 токена |
| Трансформер | `DeepPavlov/rubert-base-cased` | дообучение всех весов |

Кроме трёх моделей из ТЗ обучено ещё несколько вариантов трансформера:
uncased, conversational, RuModernBERT, BERTA и cased с аугментацией и
парафразами. Все прогоны с метриками — в таблице ниже. **В проде работает
модель v2** (`transformer_v2_2.0.0`), обученная на пересобранном датасете под
задачу «правдоподобность новостных статей»: без политики и религии, с
заведомо фейковыми новостями про кино, пришельцев и технику. Вход
нормализуется (нижний регистр, без пунктуации), поэтому модель регистро- и
пунктуационно независима по построению.

## 🆕 Датасет v2 под задачу

Старый корпус был политизирован и учил стилю источника. Для задачи
«Определение правдоподобности новостных статей» (фейки — заведомо
нереалистичные: съёмки фильмов, пришельцы, абсурдная техника) собрали v2:

- **45 226** примеров → **train 36 167 / test 9 044**, пересечение по
  `text_clean` — **0**.
- Политика и религия удалены гейтом `apanc/russian-sensitive-topics`
  (порог 0.5): осталось 58 022 из 67 546.
- **600 синтетических фейков** (кино, пришельцы, гаджеты, наука), из них
  477 в train и 120 в test.
- Очистка: HTML-сущности, ссылки, дубликаты, тексты ≤3 слов; лимит 6 000
  строк на пару `source × label`.
- Классы: 58.1 % правда / 41.9 % фейк.

```bash
python scripts/generate_synthetic_fakes.py --count 600 --batch 50
python scripts/build_v2_dataset.py
```

## 📊 Метрики v2 (честный сплит)

| Модель | Accuracy | Macro-F1 | Weighted-F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| LinearSVC | 0.7417 | 0.7320 | 0.7394 | 0.7515 | 0.8173 |
| GRU | 0.7105 | 0.7028 | 0.7095 | 0.7104 | 0.7791 |
| **RuBERT v2** | **0.7879** | **0.7841** | **0.7887** | **0.8175** | **0.8664** |

Отдельно по целевой подвыборке (120 синтетических абсурдных новостей в
тесте): RuBERT ловит **94.2 %** фейков. У старой модели v1 на тех же
примерах — 44.2 %.

Устойчивость к регистру и пунктуации у v2 — **нулевая дельта по
построению**: и train, и inference приводят текст к нижнему регистру без
пунктуации.

**Что стоит в проде.** `transformer_v8_xlmr_2.0.0` (XLM-R, ru+en) с
`FAKE_DETECTOR_NORMALIZE=1`. Метрики v2 ниже — исторические; актуальные
см. в разделе «Метрики v8».

## 🌍 Датасет v8 (мультиязычный)

- **106 167** примеров → train **84 933** / test **21 234**, пересечение по
  нормализованному тексту — **0**.
- RU **36 335** (фейки 16 043), EN **69 832**.
- Русское: Taiga (Lenta/KP/Fontanka/nplus1), Panorama (14 136 заголовков),
  danya, синтетика. Английское: ISOT, FakeNewsNet, Gonzalo, AG News, LIAR.
- Машинных переводов нет; политика и религия отсечены гейтом.
- Синтетика: **5 150** сгенерировано через `iceman-contributor-free`,
  5 099 после дедупликации, 5 085 после гейта — ~12 % класса «фейк».
- Вход нормализован (нижний регистр, без пунктуации), порог выбирается по
  **F1(fake)**, гиперпараметры — halving-поиском.

## 📊 Метрики v8 (XLM-R, ru+en)

| Срез | Accuracy | Macro-F1 | F1 (fake) | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Весь тест | 0.9087 | 0.9048 | 0.8888 | 0.9612 | 0.9710 |
| **Только RU** | **0.9125** | **0.9110** | **0.8997** | **0.9674** | **0.9703** |

Матрица ошибок (весь тест): TN 11 802, FP 938, FN 1 000, TP 7 494.
Порог **0.591** выбран по F1(fake) на валидации, `lr=3e-5`,
`weight_decay=0.05` — победитель halving-поиска.

**OOD-проба** (12 абсурдов + 12 фактов): accuracy **0.708** против 0.417
у v2. Абсурдов, названных правдой, — 5 из 12 (было 8–9).

**FactButcher** (341 проверенное утверждение): accuracy 0.434 — модель
по-прежнему не фактчекер, а оценщик правдоподобности.

Живые примеры на проде:

| Текст | Вердикт | P(fake) |
|---|---|---:|
| «Инопланетяне приземлились в центре Москвы» | фейк | 0.918 |
| «В Москве открыли станцию метро до Луны» | фейк | 0.900 |
| «Учёные выяснили, что кофе заменяет сон» | фейк | 0.975 |
| «Учёные вырастили дерево, которое говорит по-французски» | фейк | 0.976 |
| «У машины 4 колеса» | правда | 0.091 |

## 📊 Результаты v1 (историческая выборка)

| Модель | Accuracy | Macro-F1 | Weighted-F1 | PR-AUC (fake) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| LinearSVC | 0.7517 | 0.7423 | 0.7494 | 0.7680 | 0.8254 |
| GRU | 0.7276 | 0.7169 | 0.7249 | 0.7403 | 0.7980 |
| RuBERT | 0.8363 | 0.8333 | 0.8365 | 0.8895 | 0.9166 |

Метрики: accuracy, macro-F1, weighted-F1, PR-AUC (положительный класс —
`fake`), ROC-AUC. Тест — 13 401 пример, пересечение `text_clean` с train — 0.

**Внешняя проверка.** На FactButcher (341 утверждение с вердиктами
фактчекеров) v2 даёт accuracy **0.466** — ниже случайного уровня. Это
честный результат: модель по-прежнему оценивает стиль и правдоподобность
формулировки, а не проверяет факты по источникам.

## 🧪 Все модели, которые пробовали

<!-- ALL_MODELS_START -->
### Валидация (OOF / grouped holdout)

| Модель | Семейство | Accuracy | Macro-F1 | F1 (fake) | ROC-AUC | Комментарий |
|---|---|---:|---:|---:|---:|---|
| ComplementNB | классика | 0.7354 | 0.7273 | 0.6802 | 0.8114 | быстрый baseline |
| LinearSVC | классика | 0.7457 | 0.7379 | 0.6927 | 0.8196 | production-компонент |
| LogisticRegression | классика | 0.7450 | 0.7372 | 0.6918 | 0.8195 | близка к SVC |
| SGDClassifier | классика | 0.7433 | 0.7355 | 0.6898 | 0.8169 | быстрее, но шумнее |
| CNN | PyTorch | 0.6927 | 0.6808 | 0.6194 | 0.7554 | слабее на коротких текстах |
| GRU | PyTorch | 0.7053 | 0.6940 | 0.6350 | 0.7699 | нейросеть для сравнения |
| Ансамбль SVM+GRU | ансамбль | 0.7481 | — | — | — | историческая конфигурация |
| RuBERT cased | трансформер | 0.8338 | 0.8294 | — | — | сильный baseline |
| RuBERT uncased | трансформер | 0.8282 | 0.8213 | — | — | эксперимент: нечувствительна к регистру |
| RuBERT conversational | трансформер | 0.8340 | 0.8305 | — | — | разговорный русский, Telegram-стиль |
| RuModernBERT | трансформер | — | — | — | — | не завершено |
| BERTA | трансформер | — | — | — | — | не завершено |
| RuBERT + paraphrases | трансформер | 0.8194 | 0.8152 | — | — | в боте: устойчива к оформлению |

> OOF — групповая кросс-валидация внутри train; RuBERT — grouped holdout 7 658. Тест в выборе не участвовал.

### Отложенный тест (13 401)

| Модель | Семейство | Accuracy | Macro-F1 | Weighted-F1 | PR-AUC (fake) | ROC-AUC | F1 (fake) | Комментарий |
|---|---|---:|---:|---:|---:|---:|---:|---|
| ComplementNB | классика | 0.7382 | 0.7307 | 0.7372 | 0.7573 | 0.8174 | 0.6861 | быстрый baseline |
| LinearSVC | классика | 0.7517 | 0.7423 | 0.7494 | 0.7680 | 0.8254 | 0.6929 | production-компонент |
| LogisticRegression | классика | 0.7478 | 0.7360 | 0.7441 | 0.7689 | 0.8253 | 0.6803 | близка к SVC |
| SGDClassifier | классика | 0.7449 | 0.7378 | 0.7441 | 0.7566 | 0.8185 | 0.6948 | быстрее, но шумнее |
| CNN | PyTorch | 0.7147 | 0.6981 | 0.7083 | 0.7238 | 0.7877 | 0.6271 | слабее на коротких текстах |
| GRU | PyTorch | 0.7276 | 0.7169 | 0.7249 | 0.7403 | 0.7980 | 0.6617 | нейросеть для сравнения |
| RuBERT cased | трансформер | 0.8363 | 0.8333 | 0.8365 | 0.8895 | 0.9166 | 0.8112 | сильный baseline |
| RuBERT uncased | трансформер | 0.8275 | 0.8236 | 0.8274 | 0.8845 | 0.9103 | 0.7974 | эксперимент: нечувствительна к регистру |
| RuBERT conversational | трансформер | 0.8330 | 0.8304 | 0.8335 | 0.8901 | 0.9155 | 0.8096 | разговорный русский, Telegram-стиль |
| RuModernBERT | трансформер | — | — | — | — | — | — | не завершено |
| BERTA | трансформер | — | — | — | — | — | — | не завершено |
| RuBERT + paraphrases | трансформер | 0.8263 | 0.8202 | 0.8250 | 0.8773 | 0.9058 | 0.7870 | в боте: устойчива к оформлению |
| Ансамбль SVM+GRU | ансамбль | 0.7518 | 0.7457 | — | — | — | 0.7062 | историческая конфигурация |

> Все строки — финальная оценка на одном `final_test.csv`. PR-AUC считается для положительного класса `fake`.
<!-- ALL_MODELS_END -->

## 🔡 Устойчивость к регистру и пунктуации

<!-- ROBUSTNESS_START -->
| Модель | Исходный текст | Нижний регистр | Без пунктуации | Δ регистр | Δ пунктуация |
|---|---:|---:|---:|---:|---:|
| RuBERT cased | 0.8363 | 0.7771 | 0.7406 | 0.0592 | 0.0957 |
| RuBERT uncased | 0.8275 | 0.8275 | 0.7938 | 0.0000 | 0.0337 |
| RuBERT conversational | 0.8330 | 0.7905 | 0.7573 | 0.0425 | 0.0757 |
| RuBERT + paraphrases | 0.8263 | 0.8168 | 0.8094 | 0.0095 | 0.0169 |

> Accuracy на том же тесте, менялся только входной текст. Δ — падение относительно исходного варианта: меньше Δ — устойчивее модель к оформлению.
<!-- ROBUSTNESS_END -->

## 🎯 OOD-проба: абсурд против факта

<!-- OOD_START -->
| Модель | Accuracy | абсурд → «правда» | факт → «фейк» |
|---|---:|---:|---:|
| v2 RuBERT | 0.417 | 5 из 12 | 9 из 12 |
| RuBERT cased | 0.417 | 8 из 12 | 6 из 12 |
| RuBERT uncased | 0.458 | 9 из 12 | 4 из 12 |
| RuBERT conversational | 0.375 | 6 из 12 | 9 из 12 |
| RuBERT + paraphrases | 0.458 | 8 из 12 | 5 из 12 |

> Ручной набор `data/probes/ood_claims.csv`: 12 очевидных абсурдов и 12 проверяемых фактов. Это диагностика смысла, не тест.
<!-- OOD_END -->

## 🧬 Как учили смысл, а не оформление

> Этот раздел описывает эксперимент на старом корпусе (v1). Для задачи
> «правдоподобность новостей» он устарел: актуальный подход — датасет v2 и
> нормализация входа, см. разделы выше.

Обычный RuBERT цеплялся за оформление: на нижнем регистре accuracy падала
с 0.8363 до 0.7771, без пунктуации — до 0.7406. Чтобы убрать этот короткий
путь, обучение изменено:

1. **Аугментация форматирования** — к каждому тексту добавлена копия в
   нижнем регистре без пунктуации (данные ×2).
2. **Парафразы** — 8 148 перефразировок обратным переводом RU→EN→RU
   (`Helsinki-NLP/opus-mt-ru-en` + `opus-mt-en-ru`). Парафразы валидационных
   текстов исключены, чтобы не подглядывать в отложенную выборку.
3. **Регуляризация** — `label smoothing 0.1`, `weight decay 0.01`,
   опционально `R-Drop` (симметричная KL-регуляризация).
4. **Early stopping** по macro-F1 на групповой валидации.

Воспроизведение:

```bash
python scripts/build_paraphrases.py --limit 10000 --device cuda
python scripts/train_transformer.py \
  --model DeepPavlov/rubert-base-cased \
  --augment format \
  --augment-file data/prepared_datasets/paraphrases_train.csv \
  --label-smoothing 0.1 --weight-decay 0.01 \
  --out artifacts/transformer_rubert_para_2.0.0 \
  --report reports/transformer_rubert_para_metrics.json
```

Переключение модели без кода — через `.env`:

```env
FAKE_DETECTOR_TRANSFORMER_DIR=artifacts/transformer_rubert_para_2.0.0
FAKE_DETECTOR_ENSEMBLE=0
```

`FAKE_DETECTOR_ENSEMBLE=1` включает усреднение P(fake) по трём вариантам
оформления — полезно для старого cased-артефакта, новой модели не нужно.

**Граница метода.** На ручной OOD-пробе (12 абсурдов, 12 фактов) обе модели
дают ~0.42–0.46, то есть уровень угадывания. Аугментация и регуляризация
убирают зависимость от стиля, но не добавляют знаний о мире: проверка
«Земля плоская» или «метро до Луны» требует внешнего источника фактов.

## 🧭 Как устроена система

```text
Telegram: текст, голосовое или картинка
        │
        ▼
[бот aiogram] ──HTTP──► [сервер FastAPI]
                              │
                    ├─ голосовое → ASR (Vosk RU/EN)
                    ├─ картинка → OpenCode vision → описание
                    └─ текст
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
- **Изображения** — vision-модель OpenCode описывает картинку словами,
  дальше описание идёт по обычному текстовому пути. Провайдер и модель
  задаются в `.env`. Описание приходит отдельным сообщением; в промпте
  запрещены 18+, мат и оскорбления.
- **Гейт** — готовая модель `apanc/russian-sensitive-topics`; блокирует
  `politics` и `religion` (порог 0.25). Работает только в проде, в обучении
  не участвует.
- **Классификатор для бота** — **RuBERT с аугментацией и парафразами**
  (`transformer_v2_2.0.0`); обычный cased остаётся в таблице как
  baseline. Модель задаётся в `.env` через `FAKE_DETECTOR_TRANSFORMER_DIR`.

## ✅ Что нужно

- Python 3.11+ и Poetry.
- `BOT_TOKEN` — токен бота от [@BotFather](https://t.me/BotFather).
- `OPENCODE_API_KEY` — ключ [OpenCode Console](https://opencode.ai/console)
  (нужен для описания картинок; текст и голос работают и без него).
- Интернет для первой загрузки Vosk, гейта, переводчика и RuBERT.
- Локальные артефакты в `artifacts/` (`transformer_v2_2.0.0`,
  `transformer_rubert_para_2.0.0` и `fake_news_detector_2.0.0.joblib`) — в git они
  не входят; на чистом клоне обучите их командами ниже.

## 🚀 Быстрый старт

```bash
# 0. Секреты: скопируйте шаблон и заполните BOT_TOKEN и OPENCODE_API_KEY
cp .env.example .env

# 1. Зависимости
poetry install --extras "ml serve bot asr translate"

# 2. Модели распознавания речи (русская и английская)
python scripts/download_vosk.py

# 3. Обучение и сравнение (если артефактов нет локально)
python scripts/train_transformer.py --search
python scripts/build_paraphrases.py --limit 10000 --device cuda
python scripts/train_transformer.py --augment format \
  --augment-file data/prepared_datasets/paraphrases_train.csv \
  --label-smoothing 0.1 --weight-decay 0.01 \
  --out artifacts/transformer_rubert_para_2.0.0
python scripts/evaluate_all.py

# v2: датасет под задачу и прод-модель
python scripts/generate_synthetic_fakes.py --count 600 --batch 50
python scripts/build_v2_dataset.py
python scripts/train_transformer.py \
  --train-path data/prepared_datasets/v2/train.csv \
  --test-path data/prepared_datasets/v2/test.csv \
  --normalize-format --label-smoothing 0.1 \
  --out artifacts/transformer_v2_2.0.0
python scripts/evaluate_v2_classic.py
python scripts/train_v2_gru.py

# 4. Сервер
python -m uvicorn fake_detector.server.app:app --host 127.0.0.1 --port 8000

# 5. Бот (в отдельном терминале; токен — у @BotFather)
python -m fake_detector.bot.main
```

Windows (PowerShell):

```powershell
Copy-Item .env.example .env
# заполните BOT_TOKEN и OPENCODE_API_KEY в .env
python -m fake_detector.bot.main
```

Переменные окружения (читаются из `.env`):

| Переменная | Значение по умолчанию | Что делает |
|---|---|---|
| `BOT_TOKEN` | — | токен Telegram-бота |
| `OPENCODE_API_KEY` | — | ключ OpenCode для описания картинок |
| `OPENCODE_BASE_URL` | `https://opencode.ai/inference/go/v1` | API OpenCode Go |
| `OPENCODE_VISION_MODEL` | `hy4-flash` | vision-модель для картинок |
| `OPENCODE_TEXT_MODEL` | `iceman-contributor-free` | текстовая LLM (не для картинок) |
| `FAKE_DETECTOR_SERVER_URL` | `http://127.0.0.1:8000` | адрес сервера для бота |
| `FAKE_DETECTOR_MODEL_KIND` | `transformer` | `transformer` или `svc` |
| `FAKE_DETECTOR_IMAGE_MODEL` | `same` | классификатор описаний картинок: `same` (RuBERT) или `svc` |
| `FAKE_DETECTOR_TRANSFORMER_DIR` | `artifacts/transformer_v8_xlmr_2.0.0` | каталог модели |
| `FAKE_DETECTOR_ENSEMBLE` | `0` | `1` — усреднять P(fake) по вариантам оформления |
| `FAKE_DETECTOR_NORMALIZE` | `1` | `1` — приводить вход к нижнему регистру без пунктуации |
| `FAKE_DETECTOR_GATE` | `1` | `0` — отключить гейт |
| `FAKE_DETECTOR_ASR` | `1` | `0` — отключить ASR |
| `FAKE_DETECTOR_ASR_EN_DIR` | `models/vosk/vosk-model-small-en` | английская ASR-модель |
| `FAKE_DETECTOR_TRANSLATOR` | `1` | `0` — отключить перевод EN→RU |
| `FAKE_DETECTOR_TRANSLATOR_DEVICE` | `cpu` | устройство переводчика |
| `FAKE_DETECTOR_VISION` | `1` | `0` — отключить описание картинок |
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
│   ├── vision.py               # описание картинок через OpenCode
│   ├── service.py              # язык/картинка → гейт → классификатор
│   ├── server/app.py           # FastAPI
│   ├── bot/main.py             # aiogram
│   ├── pipeline.py             # обучение SVC
│   ├── registry.py             # версии моделей
│   └── cli.py                  # командный интерфейс
│
├── scripts/                    # обучение, аугментация, оценка, ASR
├── code/                       # ноутбуки с выводами
├── data/prepared_datasets/     # final_train.csv / final_test.csv, парафразы
├── data/probes/                # ручная OOD-проба: абсурд против факта
├── configs/                    # model_selection.json, карта тем гейта
├── artifacts/                  # модели, SVC-артефакт, production.json
├── reports/                    # метрики, устойчивость, OOD-проба, ошибки
├── demo/                       # аудио, расшифровки, картинки для демо
├── models/                     # Vosk и RuBERT (в git не попадают)
├── tests/                      # pytest
├── docs/                       # model_card, EXPLANATION, MODEL_RESEARCH, BPMN
├── .env.example                # шаблон секретов (сам .env не коммитится)
├── CONTRIBUTING.md             # соглашения о коммитах
└── README.md
```

## 📦 Данные

- `final_train.csv` — 53 603 строки, `final_test.csv` — 13 401.
- Разбиение групповое: `StratifiedGroupKFold` по стратам `label × source`,
  группы `text_clean`; пересечение train/test — **0**.
- Валидация — групповые фолды внутри train; тест открывается один раз.
- Политика и религия в данных **не вырезались** — их отсекает гейт в проде.
- Парафразы (`paraphrases_train.csv`) — производная аугментация, не часть
  официального сплита; валидационные тексты в неё не попадают.
- `data/probes/ood_claims.csv` — ручная диагностика (12 абсурдов, 12 фактов),
  не тест и не train.

## 🛠 Команды

```bash
# Классический пайплайн
python -m fake_detector.cli train --version 2.0.0
python -m fake_detector.cli predict "Учёные изобрели таблетку от сарказма"

# Сравнение трёх моделей на тесте
python scripts/evaluate_all.py

# Устойчивость к регистру и пунктуации, OOD-проба
python scripts/evaluate_case_robustness.py
python scripts/evaluate_ood_probe.py

# Аугментация парафразами и обучение прод-модели
python scripts/build_paraphrases.py --limit 10000 --device cuda
python scripts/train_transformer.py --augment format \
  --augment-file data/prepared_datasets/paraphrases_train.csv \
  --label-smoothing 0.1 --weight-decay 0.01 \
  --out artifacts/transformer_rubert_para_2.0.0

# Распознавание речи
python scripts/transcribe.py demo/asr_fake.mp3

# Картинка (нужен OPENCODE_API_KEY)
python scripts/demo_pipeline.py --image demo/image_example.png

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
| [`docs/model_card.md`](docs/model_card.md) | назначение, данные, метрики, ограничения |
| [`docs/EXPLANATION.md`](docs/EXPLANATION.md) | разбор ТЗ: данные, модели, ASR, бот, картинки |
| [`docs/MODEL_RESEARCH.md`](docs/MODEL_RESEARCH.md) | поиск архитектур, аугментация и регуляризация |
| [`docs/DEVLOG.md`](docs/DEVLOG.md) | дневник разработки по датам |
| [`docs/report.md`](docs/report.md) | отчёт по данным: источники, обработка, версии, метрики |
| [`docs/Model_BPMN.md`](docs/Model_BPMN.md) | место модели в процессе |
| [`docs/Model_retrain_BPMN.md`](docs/Model_retrain_BPMN.md) | триггеры и регламент переобучения |
| [`docs/README.md`](docs/README.md) | индекс документации |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Conventional Commits на английском |
| [`demo/README.md`](demo/README.md) | аудио, расшифровки и картинки для демо |

## 📓 Ноутбуки

| Ноутбук | Содержание |
|---|---|
| `code/final_project.ipynb` | итог: данные, три модели, метрики, ошибки, ASR, языки |
| `code/prepare_full_dataset.ipynb` | сборка корпуса, дедупликация, split |
| `code/trainer.ipynb` | историческое сравнение моделей на OOF |
| `code/final_model.ipynb` | историческая оценка ансамбля SVC+GRU |
| `code/EDA_ru.ipynb`, `code/EDA_en.ipynb` | EDA источников (исторические) |
