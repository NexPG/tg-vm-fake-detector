# Датасет v8 — карточка датасета

## 1. Обзор

| Параметр | Значение |
|---|---|
| Название | `tg-vm-fake-detector` — датасет v8 (финальный) |
| Задача | Бинарная классификация правдоподобности новостных статей: `0` — правда, `1` — фейк |
| Тип фейков | Заведомо нереалистичные/абсурдные новости: съёмки фильмов, пришельцы, абсурдная техника, странные происшествия |
| Языки | `ru` и `en` — нативные тексты, без машинного перевода |
| Всего примеров | **106 167** |
| Train | **84 933** |
| Валидация (grouped holdout, 15 % train) | **12 134** |
| Test | **21 234** |
| Пересечение train/test | **0** |
| Классы | правда **63 700** (60,0 %), фейк **42 467** (40,0 %) |
| Языки | русский **36 335**, английский **69 832** |
| Политика и религия | исключены гейтом `apanc/russian-sensitive-topics` |
| Машинные переводы | отсутствуют |

Датасет используется для обучения трёх обязательных моделей из ТЗ
(классика TF-IDF + линейная модель, GRU, XLM-R) и дополнительных
классических моделей. Модель для бота — XLM-R на
`FacebookAI/xlm-roberta-base`, версия `artifacts/transformer_v8_xlmr_2.0.0`.

## 2. Файлы

| Путь | Содержимое |
|---|---|
| `data/prepared_datasets/v8/train.csv` | 84 933 строки, обучающая часть (включает валидационный holdout) |
| `data/prepared_datasets/v8/test.csv` | 21 234 строки, фиксированный тест |
| `data/prepared_datasets/v8/synthetic_llm.csv` | 5 150 сгенерированных синтетических фейков (сырьё) |
| `data/prepared_datasets/v8/synthetic_llm_clean.csv` | 5 099 после near-дедупликации |
| `data/prepared_datasets/v8/synthetic_mutation.csv` | 1 164 мутации чисел/дат — в v8 не входят |
| `reports/v8_dataset_stats.json` | Машиночитаемая статистика датасета |
| `reports/v8_all_models.md` | Метрики всех моделей на тесте v8 |
| `docs/SYNTHETIC.md` | Методика синтетики и контроль качества |
| `docs/report.md` | Полный отчёт по сборке, моделям и ошибкам |

Датасеты `train.csv` и `test.csv` лежат в репозитории, поэтому ноутбук
`code/final_project.ipynb` скачивает их прямо из GitHub.

## 3. Схема CSV

Все строки в `train.csv` и `test.csv` имеют одинаковые колонки:

| Колонка | Тип | Описание |
|---|---|---|
| `text` | string | Исходный текст новости (заголовок/короткая заметка) |
| `label` | int | `0` — правда/реальная новость, `1` — фейк |
| `source` | string | Идентификатор источника (`taiga_lenta`, `panorama`, `isot_fake`, …) |
| `lang` | string | Язык: `ru` или `en` |
| `norm` | string | Нормализованный текст: нижний регистр, пунктуация заменена пробелами, пробелы схлопнуты |

Примеры строк:

| `text` | `label` | `source` | `lang` |
|---|---:|---|---|
| «Американец подал в суд на больницу за выброшенную на свалку ногу» | 0 | `taiga_lenta` | `ru` |
| «Режиссёр новой комедии заменил массовку на специально обученных воздушных шариков.» | 1 | `synthetic_llm` | `ru` |
| `Sony's new handheld video game system PSP to enter market in Dec. TOKYO, Oct 27, 2004` | 0 | `ag_news` | `en` |
| `Ricky Martin And Eva Longoria Fight For Puerto Rico At The Global Gift Gala Miami` | 0 | `gossipcop_real` | `en` |

Дополнительная колонка `text_clean` **не хранится в CSV** и вычисляется
загрузчиком `fake_detector.data.datasets.load_dataset`:

- очистка HTML-сущностей и тегов, ссылок, `\xa0`, лишних пробелов;
- нижний регистр, `ё → е`;
- токенизация, удаление стоп-слов и коротких токенов;
- лемматизация кириллицы через `pymorphy3`.

Классические модели и GRU обучаются на `text_clean`; трансформер XLM-R — на
`norm` (нормализованный исходный текст) с той же нормализацией в проде.

## 4. Распределение по сплитам

| Сплит | Всего | Правда | Фейк | RU | EN |
|---|---:|---:|---:|---:|---:|
| Train (`train.csv`) | 84 933 | 50 960 | 33 973 | 29 068 | 55 865 |
| Test (`test.csv`) | 21 234 | 12 740 | 8 494 | 7 267 | 13 967 |
| **Итого** | **106 167** | **63 700** | **42 467** | **36 335** | **69 832** |

Распределение по языкам и классам:

| Язык | Правда | Фейк | Всего |
|---|---:|---:|---:|
| RU | 20 292 | 16 043 | 36 335 |
| EN | 43 408 | 26 424 | 69 832 |
| **Итого** | **63 700** | **42 467** | **106 167** |

В тесте 17 источников; русское подмножество теста (7 267 строк) используется
для отдельной оценки XLM-R.

## 5. Источники

### 5.1. Русские источники

| `source` | Источник | Правда | Фейк | Всего |
|---|---|---:|---:|---:|
| `taiga_lenta` | Taiga / Lenta | 4 344 | 0 | 4 344 |
| `taiga_kp` | Taiga / KP | 5 255 | 0 | 5 255 |
| `taiga_fontanka` | Taiga / Fontanka | 4 443 | 0 | 4 443 |
| `taiga_nplus1` | Taiga / N+1 | 4 482 | 0 | 4 482 |
| `panorama` | Panorama (sitemap crawl) | 0 | 10 267 | 10 267 |
| `danya` | Корпус Danya (проект) | 1 768 | 91 | 1 859 |
| `synthetic` | Ранняя синтетика проекта | 0 | 600 | 600 |
| `synthetic_llm` | Синтетика `iceman-contributor-free` | 0 | 5 085 | 5 085 |
| **Итого RU** | | **20 292** | **16 043** | **36 335** |

Taiga: <https://linghub.ru/static/Taiga/>. Panorama: публичный сайт,
sitemap-обход (<https://panorama.pub/sitemap.xml>).

### 5.2. Английские источники

| `source` | Источник | Правда | Фейк | Всего |
|---|---|---:|---:|---:|
| `ag_news` | AG News (sports/business/tech) | 18 433 | 0 | 18 433 |
| `isot_real` | ISOT / True.csv | 4 946 | 0 | 4 946 |
| `isot_fake` | ISOT / Fake.csv | 0 | 7 457 | 7 457 |
| `gossipcop_real` | FakeNewsNet / GossipCop real | 9 371 | 0 | 9 371 |
| `gossipcop_fake` | FakeNewsNet / GossipCop fake | 0 | 4 695 | 4 695 |
| `politifact_real` | FakeNewsNet / PolitiFact real | 290 | 0 | 290 |
| `politifact_fake` | FakeNewsNet / PolitiFact fake | 0 | 409 | 409 |
| `gonzalo` | Gonzalo fake_news | 8 145 | 11 057 | 19 202 |
| `liar` | LIAR | 2 223 | 2 806 | 5 029 |
| **Итого EN** | | **43 408** | **26 424** | **69 832** |

Числа в таблицах — итоговые строки в `train.csv` + `test.csv` (после
фильтрации, дедупликации и гейта), они совпадают с
`reports/v8_dataset_stats.json`.

### 5.3. Откуда скачаны исходники и что именно взято

Сырые датасеты не коммитятся в git (каталоги `data/raw_datasets/` и
`data/prepared_datasets/*` в `.gitignore`); в репозитории лежит уже собранный
v8. Скрипт сборки — `scripts/build_multilingual_dataset.py`.

| `source` в v8 | Откуда взят датасет | Ожидаемый локальный файл | Что берём и как получены метки |
|---|---|---|---|
| `taiga_lenta`, `taiga_kp`, `taiga_fontanka`, `taiga_nplus1` | **Taiga** — <https://linghub.ru/static/Taiga/> (исследовательский корпус, `Lenta`, `KP`, `Fontanka`, `nplus1`) | `data/raw_datasets/taiga/extracted/{Lenta,KP,Fontanka,nplus1}.db` (SQLite) | Поле `textname` из таблицы `meta`; длина 25–180 символов, фильтр кириллицы, дедупликация, не более 10 000 на источник. Метка `0` (правда). |
| `panorama` | **Panorama** — публичный сайт сатирических новостей <https://panorama.pub/> | `data/raw_datasets/panorama/headlines.csv` — создаётся `scripts/crawl_panorama.py` | Заголовки из sitemap <https://panorama.pub/sitemap.xml>, очистка и фильтр длины. Метка `1` (фейк). |
| `danya` | **Danya** — корпус проекта (нативные русские новости/фейки) | `data/prepared_datasets/final_train.csv`, `data/prepared_datasets/final_test.csv` (в репозитории) | Строки `source == danya_train`, только поля `text` и `label`, дедупликация. Метки сохранены (`0` правда / `1` фейк). |
| `synthetic_llm` | **Синтетика** через OpenCode Go (`iceman-contributor-free`) | `data/prepared_datasets/v8/synthetic_llm_clean.csv` (в репозитории; 5 099 после near-dedup) | 5 150 сгенерировано → 51 почти-дубликат удалён → 5 099 → после гейта 5 085. Метка `1` (фейк). |
| `synthetic` | **Ранняя синтетика проекта** (600 фейков) | `data/prepared_datasets/v2/synthetic_fakes.csv` (локальный файл предшествующей итерации, не в git) | Поля `text`, `label`; метка `1` (фейк). |
| `isot_real`, `isot_fake` | **ISOT Fake News Dataset** — <https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset> (оригинал: <https://onlineacademiccommunity.uvic.ca/isot/>) | `data/raw_datasets/en/isot_true.csv`, `data/raw_datasets/en/isot_fake.csv` | Заголовок `title`; `True.csv` → метка `0` (`isot_real`), `Fake.csv` → метка `1` (`isot_fake`); длина 25–180 символов и дедупликация. |
| `gossipcop_real`, `gossipcop_fake`, `politifact_real`, `politifact_fake` | **FakeNewsNet** — <https://github.com/KaiDMML/FakeNewsNet> (файлы в `dataset/`) | `data/raw_datasets/en/{gossipcop,politifact}_{real,fake}.csv` | Заголовок `title`; `*_real.csv` → метка `0`, `*_fake.csv` → метка `1`; фильтр длины 25–180 и дедупликация. |
| `gonzalo` | **GonzaloA/fake_news** — <https://huggingface.co/datasets/GonzaloA/fake_news> | `data/raw_datasets/en/gonzalo_train.parquet` | Поле `title` как текст; исходная метка инвертируется: `1 → 0` (правда), `0 → 1` (фейк); фильтр длины 25–180. |
| `ag_news` | **AG News** — <https://huggingface.co/datasets/fancyzhx/ag_news> (оригинал: <http://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html>) | `data/raw_datasets/en/ag_news_train.parquet` | Классы sports/business/sci-tech, текст обрезается до `(` (заголовок без источника), длина 25–180, не более 30 000. Метка `0` (правда). |
| `liar` | **LIAR** — <https://www.cs.ucsb.edu/~william/data/liar_dataset.zip> (также <https://huggingface.co/datasets/ucsbai/liar>) | `data/raw_datasets/en/liar_train.tsv` | Колонка `statement` (индекс 2) как текст; вердикт (индекс 1): `true`/`mostly-true` → `0`, `false`/`pants-fire` → `1`; остальные вердикты (`half-true`, `barely-true`) отбрасываются; фильтр длины 25–180 и дедупликация. |

Все русские источники перед попаданием в v8 дополнительно проходят гейт
`apanc/russian-sensitive-topics` (политика/религия); для `panorama` порог
мягче (0.7), `synthetic_llm` проходит гейт (5 085 из 5 099), а `danya` и
ранняя синтетика `synthetic` гейт не проходят (`GATE_SKIP`). Английские
источники не гейтятся. Машинных переводов нет: русские тексты взяты из
русских источников, английские — из английских.

Практические ссылки и исходники:

- Taiga: <https://linghub.ru/static/Taiga/>
- Panorama: <https://panorama.pub/sitemap.xml> (краулер `scripts/crawl_panorama.py`)
- ISOT: Kaggle `clmentbisaillon/fake-and-real-news-dataset` / UVic ISOT
- FakeNewsNet: GitHub `KaiDMML/FakeNewsNet`, каталог `dataset/`
- Gonzalo: Hugging Face `GonzaloA/fake_news`
- AG News: Hugging Face `fancyzhx/ag_news` / оригинальный корпус AG
- LIAR: `liar_dataset.zip` (UCSB) / Hugging Face `ucsbai/liar`
- Danya и ранняя синтетика: внутренние файлы проекта

## 6. Сборка и фильтрация

1. **Чистка текста**: HTML-сущности, `\xa0`, ссылки, пробелы.
2. **Фильтры длины и языка**: отбрасывание слишком коротких текстов (≤ 3
   слов) и невалидных языковых строк.
3. **Гейт чувствительных тем**: `apanc/russian-sensitive-topics` (RuBERT,
   393 темы, 18 тем верхнего уровня); исключаются `politics` и `religion`
   (порог при сборке 0.5, в проде 0.25).
4. **Дедупликация**: по нормализованному тексту `norm`; дубликаты одного
   текста попадают в одну группу сплита.
5. **Синтетика**: только русскоязычные абсурдные новости; подробнее —
   `docs/SYNTHETIC.md`.
6. **Нормализация для трансформера**: `normalize_style` — нижний регистр,
   пунктуация удалена; одинаково в обучении и проде.

### Синтетика: зачем и как работает

Публичных русскоязычных фейков мало (Panorama, Danya, фактчекинг), а редких
абсурдных тем (пришельцы, невозможная техника, странные происшествия) в
реальных корпусах почти нет. Синтетика закрывает эти темы, но остаётся
**меньшинством** класса «фейк» (~12 % от `synthetic_llm` и ~13,4 % вместе с
ранней синтетикой), чтобы модель не выучила только стиль генератора.

**1. Генерация (`scripts/generate_synthetic_v2.py`).**

- Провайдер: OpenCode Go, endpoint `/chat/completions`, модель
  `iceman-contributor-free`; параметры: `reasoning_effort=low`,
  `temperature=1.0`, `top_p=0.95`, `max_tokens=8000`.
- Запросы идут батчами (в финальном запуске `--batch 50 --concurrency 10`) с
  повтором при `429` и `5xx`.
- 12 тем по кругу: кино, пришельцы, техника, наука, космос, животные, еда,
  погода, транспорт, медицина, архитектура, спорт.
- Промпт: одно предложение в стиле новостной заметки, 8–16 слов, с явным
  абсурдным элементом; запрещены политика, религия, война, насилие, 18+,
  реальные люди и оскорбления.
- Результат пишется в `data/prepared_datasets/v8/synthetic_llm.csv`:
  колонки `text`, `label=1`, `source=synthetic_llm`.

**2. Постфильтр каждой строки (`clean_line`).**

- убираются нумерация/маркеры списка, HTML-сущности и кавычки;
- длина 35–180 символов, 8–18 слов;
- доля кириллицы среди букв ≥ 85 %;
- стоп-лист (политика, религия, война, 18+, известные имена);
- не менее 5 пробелов, строка не заканчивается запятой, дефисом или
  двоеточием;
- точная дедупликация без учёта регистра.

**3. Контроль качества (`scripts/check_synthetic.py`).**

- Точные дубли удаляются; почти-дубли ищутся по TF-IDF (слова 1–2) и
  косинусной близости ≥ 0,9; удалён 51 почти-дубликат.
- Результат — `synthetic_llm_clean.csv` и `reports/synthetic_qc.json`:
  5 150 сгенерировано → 5 099 чистых; 0 точных дублей, 0 попаданий
  стоп-листа, 0 запрещённых тем; медиана 10 слов (8–13), абсурдный маркер в
  47,6 % строк; распределение по темам сохранено в отчёте.

**4. Гейт и включение в v8.**

- `synthetic_llm_clean.csv` проходит гейт `apanc/russian-sensitive-topics`
  (порог 0.5): остаётся **5 085** строк с `source=synthetic_llm`.
- Дополнительно в v8 входят **600** ранних синтетических фейков
  (`source=synthetic`, файл `data/prepared_datasets/v2/synthetic_fakes.csv`).
- Итого в v8: **5 685** синтетических фейков из 42 467 (~13,4 % класса
  «фейк»); они распределены между train и test общим групповым сплитом.
- Метки `label=1` у синтетики заведомо известны; в текстах нет ссылок на
  реальные события.

**5. Чего не делаем.**

- Не используем мутации чисел/дат (`synthetic_mutation.csv` в v8 не входит):
  BERT не знает фактов, замена чисел — шум, а не абсурд.
- Не делаем синтетику большинством класса и не заменяем ею реальные фейки.
- Помним про риск остаточного стиля генератора; поэтому в отчётах отдельно
  смотрим метрики на реальных фейках (Panorama) и OOD-пробе.

Подробная методика и литературный контекст — в `docs/SYNTHETIC.md`;
машиночитаемый контроль — `reports/synthetic_qc.json`.

## 7. Разбиение train/val/test

- **Тест** (`test.csv`) — фиксированный, открывается один раз для финальной
  оценки всех моделей.
- **Валидация** — групповой holdout 15 % от train (`12 134` строки):
  `StratifiedGroupKFold` по стратам `label × source`, группы — `norm`.
  Используется для early stopping, выбора порогов и финальных
  гиперпараметров на этапе исследования.
- **Train/Test пересечение** по `norm` и по `text` — `0`.
- В `train.csv` и `test.csv` нет пропусков и дубликатов `norm`.

## 8. Использование и ограничения

**Назначение:** классификация новостных утверждений в Telegram-боте
(текст, голосовое после ASR Vosk, описание картинки после vision OpenCode).
Модель оценивает правдоподобность формулировки, а не проверяет факты по
источникам.

**Ограничения:**

- Не фактчекер: на FactButcher accuracy 0.434.
- Абсурд в правдоподобном научном стиле может пройти как «правда».
- Короткие бытовые утверждения вне новостного домена — вне распределения.
- Синтетика — меньшинство класса «фейк»; возможен остаточный стиль
  генератора.
- Политика и религия блокируются гейтом до классификатора.

**Этика и данные:**

- Только публичные новостные/сатирические тексты; персональные данные не
  собираются.
- Разметка: `0/1` по источнику/корпусу; синтетика заведомо помечена как
  фейк.
- Лицензии источников: Taiga — исследовательское использование; Panorama —
  публичный сайт с разрешённым обходом sitemap; ISOT/FakeNewsNet/Gonzalo/AG
  News/LIAR — публичные/исследовательские наборы. Перед коммерческим
  использованием проверяйте лицензии первоисточников.

## 9. Воспроизведение и ссылки

```bash
python scripts/generate_synthetic_v2.py --count 5000 --batch 50 --concurrency 10
python scripts/check_synthetic.py
python scripts/build_multilingual_dataset.py --out-dir data/prepared_datasets/v8 --ratio 1.5
```

Проверка и обучение в Colab — `code/final_project.ipynb`; статистика —
`reports/v8_dataset_stats.json`; полный отчёт — `docs/report.md`; методика
синтетики — `docs/SYNTHETIC.md`.

Репозиторий: <https://github.com/NexPG/tg-vm-fake-detector> (ветка
`final-project`).
