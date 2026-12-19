# Отчёт: детектор фейковых новостей (финальная версия, датасет v8)

## 1. Задача

«Обнаружение фейковых новостей: определение правдоподобности новостных
статей». Фейки — заведомо нереалистичные новости (съёмки фильмов,
пришельцы, абсурдная техника). Политику и религию избегаем. Решение —
обученный классификатор, без LLM в инференсе.

## 2. Данные

### 2.1. Финальный датасет v8

Полная карточка датасета: [`docs/DATASET.md`](DATASET.md).

| Параметр | Значение |
|---|---:|
| Всего | **106 167** |
| Train | 84 933 |
| Валидация (grouped holdout, 15 % train) | 12 134 |
| Test | 21 234 |
| Пересечение train/test | **0** |
| RU / EN | 36 335 / 69 832 |
| Правда / фейк | 63 700 / 42 467 |

Разбиение общее для всех моделей: `StratifiedGroupKFold` по стратам
`label × source`, группы — нормализованный текст. Валидация — групповой
holdout внутри train; тест не участвует в выборе настроек.

### 2.2. Русские источники

| Источник | Класс | Объём | Как получен |
|---|---|---:|---|
| Taiga: Lenta, KP, Fontanka, nplus1 | правда | 18 524 | [linghub.ru/static/Taiga](https://linghub.ru/static/Taiga/) |
| Panorama | фейк | 10 267 | [sitemap](https://panorama.pub/sitemap.xml), crawl |
| Danya | правда/фейк | 1 768 / 91 | исходный корпус проекта |
| Синтетика (`synthetic_llm` + `synthetic`) | фейк | 5 085 + 600 | `iceman-contributor-free` (OpenCode Go) + ранняя синтетика |

### 2.3. Английские источники

| Источник | Класс | Объём | Доступ |
|---|---|---:|---|
| ISOT (Fake/True) | фейк/правда | 7 457 / 4 946 | Kaggle, public |
| FakeNewsNet (gossipcop, politifact) | фейк/правда | 5 104 / 9 661 | GitHub, research |
| Gonzalo fake_news | фейк/правда | 11 057 / 8 145 | HuggingFace |
| AG News (sports/business/tech) | правда | 18 433 | public |
| LIAR | фейк/правда | 2 806 / 2 223 | public |

Машинных переводов нет. Политика и религия удалены гейтом
`apanc/russian-sensitive-topics` (порог 0.5).

### 2.4. Синтетика

- Модель: `iceman-contributor-free`, `reasoning_effort=low`,
  `temperature=1.0`, `top_p=0.95`.
- 12 тем: кино, пришельцы, техника, наука, космос, животные, еда, погода,
  транспорт, медицина, архитектура, спорт.
- 5 150 сгенерировано → 5 099 после удаления почти-дубликатов → 5 085 после
  гейта (`synthetic_llm`) + 600 ранних синтетических фейков (`synthetic`);
  всего 5 685 — ~13,4 % класса «фейк».
- Контроль: 0 точных дублей, 0 запрещённых тем, медиана 10 слов, абсурдный
  маркер в 47.6 % (остальные — абсурд без ключевых слов).
- Мутации чисел/дат не использовались: BERT не знает фактов, это шум.

## 3. Обработка

1. Чистка HTML-сущностей, `\xa0`, ссылок, пробелов.
2. Фильтры длины и кириллицы, отбрасывание ≤3 слов.
3. Дедупликация по нормализованному тексту и `text_clean`.
4. Гейт политики/религии (порог 0.5, GPU).
5. Групповой стратифицированный сплит.
6. Нормализация входа для трансформера: нижний регистр, без пунктуации —
   одинаково в обучении и в проде.

## 4. Модели

| Модель | Что дообучали | Настройки |
|---|---|---|
| LinearSVC | TF-IDF слова 1–2 + символы 3–5 | порог по F1(fake) |
| LogisticRegression | TF-IDF слова 1–2 + символы 3–5 | порог по F1(fake) |
| SGDClassifier | TF-IDF слова 1–2 + символы 3–5 | порог по F1(fake) |
| ComplementNB | TF-IDF слова 1–2 + символы 3–5 | порог по F1(fake) |
| GRU (PyTorch) | эмбеддинги + GRU + голова | 7 эпох, порог по F1(fake) |
| XLM-R | **все веса** `FacebookAI/xlm-roberta-base` | halving: `lr=3e-5`, `wd=0.05`, 2 эпохи, early stopping |

Порог всех моделей выбирался на валидации по **F1(fake)**. Для XLM-R
halving-поиск: 6 конфигов на 5 % fit → топ-2 на 15 % → полное обучение.
Дополнительные классические модели обучены на том же train и проверены на той
же валидации и том же тесте v8.

## 5. Метрики на тесте

| Модель | Семейство | Accuracy | Macro-F1 | Weighted-F1 | Precision (fake) | Recall (fake) | F1 (fake) | PR-AUC (fake) | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XLM-R** | трансформер | **0.9087** | **0.9048** | **0.9087** | **0.8888** | **0.8823** | **0.8855** | **0.9612** | **0.9710** |
| GRU | PyTorch | 0.8852 | 0.8787 | 0.8843 | 0.8859 | 0.8183 | 0.8508 | 0.9403 | 0.9528 |
| LinearSVC | классика | 0.8786 | 0.8725 | 0.8781 | 0.8653 | 0.8249 | 0.8446 | 0.9291 | 0.9473 |
| LogisticRegression | классика | 0.8773 | 0.8711 | 0.8767 | 0.8644 | 0.8222 | 0.8428 | 0.9290 | 0.9469 |
| SGDClassifier | классика | 0.8652 | 0.8586 | 0.8647 | 0.8454 | 0.8113 | 0.8280 | 0.9140 | 0.9379 |
| ComplementNB | классика | 0.8446 | 0.8382 | 0.8446 | 0.8048 | 0.8073 | 0.8060 | 0.9046 | 0.9269 |

XLM-R только на русском подмножестве теста (n = 7 267): accuracy 0.9125,
macro-F1 0.9110, weighted-F1 0.9124, precision(fake) 0.9104, recall(fake)
0.8894, F1(fake) 0.8997, PR-AUC 0.9674, ROC-AUC 0.9703.

![Сравнение метрик всех моделей](../reports/model_comparison_v8.png)

![Матрицы ошибок всех моделей](../reports/confusion_matrices_v8.png)

### Матрицы ошибок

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

## 6. Разбор ошибок

| Тип | Текст | Истина | Прогноз | Скор | Причина |
|---|---|---|---:|---:|---|
| FP | «Rapper Drake gives away US $1 million on set of God’s Plan video» | правда | фейк | 0.973 | стиль сплетни, похож на фейк |
| FP | «Спектакль «Флатландия» вдохновил инженера на создание «гаптического сэндвича» для слепых» | правда | фейк | 0.973 | необычная лексика |
| FN | «Нейросеть вылечили от психического заболевания» | фейк | правда | 0.070 | абсурд в правдоподобном научном стиле |
| FN | «В Мурманске похищено несколько тысяч кубометров вакуума» | фейк | правда | 0.071 | сатира без явных маркеров |

Основные ошибки — на границе «необычная реальная новость» и «абсурд в
правдоподобном стиле».

## 7. Дополнительные проверки

- **OOD-проба** (12 абсурдов + 12 фактов): accuracy 0.708; абсурдов в
  «правде» — 5 из 12.
- **FactButcher** (341 проверенное утверждение): accuracy 0.434. Модель
  оценивает правдоподобность, а не проверяет факты.
- **Регистр и пунктуация**: инвариантность по построению (нормализация
  входа).

## 8. Воспроизводимость

```bash
python scripts/generate_synthetic_v2.py --count 5000 --batch 50 --concurrency 10
python scripts/check_synthetic.py
python scripts/build_multilingual_dataset.py --out-dir data/prepared_datasets/v8 --ratio 1.5

python scripts/train_transformer.py \
  --model FacebookAI/xlm-roberta-base \
  --train-path data/prepared_datasets/v8/train.csv \
  --test-path data/prepared_datasets/v8/test.csv \
  --normalize-format --halving-search --select-metric f1_fake \
  --epochs 2 --lr 2e-5 \
  --out artifacts/transformer_v8_xlmr_2.0.0 \
  --report reports/v8_xlmr_metrics.json

python scripts/evaluate_v2_classic.py --train ... --test ... --out reports/v8_classic_metrics.json
python scripts/train_v2_gru.py --train ... --test ... --out reports/v8_gru_metrics.json
python scripts/evaluate_ru_subset.py
python scripts/evaluate_ood_probe.py
python scripts/evaluate_factbutcher.py
python scripts/render_all_models_v8.py
```

Артефакты: `artifacts/transformer_v8_xlmr_2.0.0`, отчёты — `reports/v8_*`.

## 9. Лицензии и этика

- Taiga — исследовательское использование; Panorama — публичный сайт,
  robots.txt разрешает обход; ISOT/FakeNewsNet — public/research.
- Персональные данные не собираются; тексты публичные.
- Политика и религия исключены из обучения и блокируются на входе.

## 10. Ограничения

- Не фактчекер: FactButcher 0.434.
- Абсурд в правдоподобном стиле может пройти как «правда».
- Короткие утверждения вне новостного домена — вне распределения.
