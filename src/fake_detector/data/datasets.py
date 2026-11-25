"""Работа с датасетами: чтение сырых файлов, сборка, разбиение, загрузка.

Содержит логику из ``EDA_ru.ipynb`` и ``EDA_en.ipynb`` (сборка источников)
и финальную очистку/стратификацию из ``prepare_full_dataset.ipynb``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from fake_detector.config import RANDOM_STATE, TRAIN_RATIO
from fake_detector.data.cleaning import clean_text

logger = logging.getLogger(__name__)

#: Обязательные колонки готового датасета.
REQUIRED_COLUMNS: frozenset[str] = frozenset({"text", "label", "source"})

#: Слово без цифр, с дефисом или апострофом внутри: «из-за», «don't».
_WORD_RE = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*", re.UNICODE)

#: Метки PUBHEALTH → наши классы. «mixture» трактуется как фейк.
PUBHEALTH_LABEL_MAP: dict[str, int] = {"true": 0, "false": 1, "mixture": 1}

#: Метки stance-датасетов → наши классы (stance = отношение новости к теме).
STANCE_LABEL_MAP: dict[str, int] = {"agree": 0, "disagree": 1}

#: Кодировки и разделители, которые перебираются при чтении сырых файлов.
_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1251")


def count_words(text: str) -> int:
    """Считает слова в тексте, игнорируя пунктуацию и числа.

    Args:
        text: Исходный текст.

    Returns:
        Количество слов; для ``None`` и нестроковых значений — ``0``.
    """
    if text is None:
        return 0
    return len(_WORD_RE.findall(str(text)))


def read_any(path: str | Path) -> pd.DataFrame:
    """Читает CSV/TSV файл, перебирая кодировки и разделители.

    Исходные датасеты приходят из разных источников и не имеют единой
    кодировки, поэтому вместо ручного подбора параметров делается перебор.

    Args:
        path: Путь к файлу.

    Returns:
        DataFrame с нормализованными именами колонок.

    Raises:
        FileNotFoundError: Если файла нет.
        RuntimeError: Если не удалось прочитать файл ни одной комбинацией
            кодировки и разделителя.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Файл не найден: {file_path}")

    separators = ("\t",) if file_path.suffix.lower() == ".tsv" else (",", "\t", ";")
    last_error: Exception | None = None

    for encoding in _ENCODINGS:
        for separator in separators:
            try:
                frame = pd.read_csv(
                    file_path,
                    sep=separator,
                    encoding=encoding,
                    engine="python",
                    on_bad_lines="skip",
                )
            except Exception as error:  # noqa: PERF203 - перебор комбинаций
                last_error = error
                continue

            frame.columns = [
                str(col).replace("\ufeff", "").strip() for col in frame.columns
            ]
            if frame.shape[1] >= 2:
                logger.info(
                    "Прочитан %s: sep=%r enc=%s shape=%s",
                    file_path.name,
                    separator,
                    encoding,
                    frame.shape,
                )
                return frame

    raise RuntimeError(f"Не удалось прочитать {file_path.name}: {last_error}")


def find_column(frame: pd.DataFrame, *candidates: str) -> str:
    """Ищет колонку по точному имени или по вхождению подстроки.

    Args:
        frame: DataFrame, в котором ищем колонку.
        *candidates: Имена-кандидаты в порядке приоритета.

    Returns:
        Найденное имя колонки.

    Raises:
        KeyError: Если ни один кандидат не подошёл.
    """
    lookup = {col.lower().strip(): col for col in frame.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    for candidate in candidates:
        for col in frame.columns:
            if candidate.lower() in col.lower():
                return col
    raise KeyError(f"Колонка {candidates} не найдена. Есть: {list(frame.columns)}")


def pack(
    text: pd.Series,
    label: pd.Series,
    source: str,
    *,
    orig_lang: str | None = None,
) -> pd.DataFrame:
    """Приводит сырой фрагмент источника к единому формату датасета.

    Отбрасываются пустые строки и строки, где текст превратился в ``"nan"``.

    Args:
        text: Серия исходных текстов.
        label: Серия меток 0/1.
        source: Название источника (для отчётов по доменам).
        orig_lang: Язык оригинала (``ru``/``en``); ``None`` — не указывать.

    Returns:
        DataFrame с колонками ``text``, ``label``, ``source`` и, если задан,
        ``orig_lang``.
    """
    data: dict[str, pd.Series] = {
        "text": text.astype(str).str.strip(),
        "label": label,
        "source": source,
    }
    if orig_lang is not None:
        data["orig_lang"] = orig_lang

    frame = pd.DataFrame(data)
    frame = frame[frame["text"].ne("") & ~frame["text"].str.lower().eq("nan")]
    frame = frame.copy()
    frame["label"] = frame["label"].astype(int)
    return frame.reset_index(drop=True)


def build_russian_frame(raw_dir: str | Path, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Собирает русскую часть датасета из пяти источников.

    Источники и разметка:

    * ``panorama`` — заголовки «Panorama» (1, целиком фейк);
    * ``nplus1`` — заголовки N+1 (0, целиком правда);
    * ``danya`` — заголовки из «Даня» с полем ``is_fake``;
    * ``test_stances`` / ``train_stances`` — заголовки с меткой stance,
      где ``agree`` трактуется как правда, ``disagree`` — как фейк.

    Args:
        raw_dir: Каталог с сырыми файлами.
        seed: Seed для воспроизводимости.

    Returns:
        DataFrame с колонками ``text``, ``label``, ``source``.
    """
    raw_path = Path(raw_dir)
    parts: list[pd.DataFrame] = []

    panorama = read_any(raw_path / "metatable.csv")
    parts.append(pack(panorama[find_column(panorama, "title")], 1, "panorama"))

    nplus1 = read_any(raw_path / "newmetadata.csv")
    parts.append(pack(nplus1[find_column(nplus1, "textname")], 0, "nplus1"))

    danya = read_any(raw_path / "train.tsv")
    parts.append(
        pack(
            danya[find_column(danya, "title")],
            danya[find_column(danya, "is_fake")],
            "danya_train",
        )
    )

    stances_test = read_any(raw_path / "test_stances_unlebeledb.csv")
    parts.append(
        pack(
            stances_test[find_column(stances_test, "Headline1")],
            1 - stances_test[find_column(stances_test, "label")].astype(int),
            "test_stances",
        )
    )

    stances_train = read_any(raw_path / "train_stances.csv")
    mapped = (
        stances_train[find_column(stances_train, "Stance")]
        .astype(str)
        .str.lower()
        .str.strip()
        .map(STANCE_LABEL_MAP)
    )
    valid = mapped.notna()
    logger.info("train_stances: отброшено %d строк", int((~valid).sum()))
    parts.append(
        pack(
            stances_train.loc[valid, find_column(stances_train, "Headline1")],
            mapped.loc[valid],
            "train_stances",
        )
    )

    frame = pd.concat(parts, ignore_index=True)
    logger.info("RU датасет: %d строк", len(frame))
    return frame


def build_english_frame(raw_dir: str | Path, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Собирает английскую часть датасета из четырёх источников.

    Источники и разметка:

    * ``gossipcop`` — заголовки, реальные подвыравниваются по объёму фейков;
    * ``pubhealth`` — факт-чекинговые утверждения (claims), true/false/mixture;
    * ``onion_huffpost`` — заголовки Onion (сарказм) и HuffPost,
      ``is_sarcastic=1`` трактуется как фейк.

    Args:
        raw_dir: Каталог с сырыми файлами.
        seed: Seed для сэмплирования.

    Returns:
        DataFrame с колонками ``text``, ``label``, ``source``, ``orig_lang``.
    """
    raw_path = Path(raw_dir)
    parts: list[pd.DataFrame] = []

    fake = read_any(raw_path / "gossipcop_fake_en.csv")
    real = read_any(raw_path / "gossipcop_real_en.csv")
    fake_part = pack(fake["title"], 1, "gossipcop", orig_lang="en")
    real_part = pack(real["title"], 0, "gossipcop", orig_lang="en")
    real_part = real_part.sample(
        n=min(len(fake_part), len(real_part)), random_state=seed
    )
    parts.extend([fake_part, real_part])

    for filename, source in (
        ("train_en.tsv", "pubhealth_train"),
        ("dev_en.tsv", "pubhealth_dev"),
        ("test_en.tsv", "pubhealth_test"),
    ):
        frame = read_any(raw_path / filename)
        labels = (
            frame["label"].astype(str).str.lower().str.strip().map(PUBHEALTH_LABEL_MAP)
        )
        valid = labels.notna() & frame["claim"].notna()
        logger.info("%s: взято %d из %d", filename, int(valid.sum()), len(frame))
        parts.append(
            pack(frame.loc[valid, "claim"], labels.loc[valid], source, orig_lang="en")
        )

    sarcasm = pd.read_json(
        raw_path / "Sarcasm_Headlines_Dataset_v2_en.json", lines=True
    )
    parts.append(
        pack(
            sarcasm["headline"],
            sarcasm["is_sarcastic"].astype(int),
            "onion_huffpost",
            orig_lang="en",
        )
    )

    frame = pd.concat(parts, ignore_index=True)
    frame = frame.drop_duplicates(subset=["text"]).reset_index(drop=True)
    logger.info("EN датасет: %d строк", len(frame))
    return frame


def make_stratum(frame: pd.DataFrame) -> pd.Series:
    """Строит ключ совместной стратификации по метке и источнику.

    Нужен, чтобы в train/test попали все комбинации «метка × домен», а не
    только метки: без этого редкий источник целиком ушёл бы в одну выборку.

    Args:
        frame: DataFrame с колонками ``label`` и ``source``.

    Returns:
        Серия строк вида ``"1|||gossipcop"``.

    Raises:
        KeyError: Если в DataFrame нет колонок ``label`` или ``source``.
    """
    missing = {"label", "source"} - set(frame.columns)
    if missing:
        raise KeyError(f"Нужны колонки label и source, нет: {missing}")

    source = frame["source"].fillna("__MISSING_SOURCE__").astype(str)
    return frame["label"].astype(str) + "|||" + source


def split_train_test(
    frame: pd.DataFrame,
    *,
    train_ratio: float = TRAIN_RATIO,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Делит датасет на train/test без утечки похожих текстов.

    Разбиение групповое: ключ группы — ``text_clean``. Строки, которые после
    очистки совпали, всегда попадают в одну выборку. Дополнительно
    выкидываются тексты короче трёх слов — на них модель выучивается, но они
    бесполезны в проде.

    Args:
        frame: Исходный DataFrame.
        train_ratio: Доля обучающей выборки.
        random_state: Seed для воспроизводимости.

    Returns:
        Кортеж ``(train, test)`` с перезапущенными индексами.

    Raises:
        ValueError: Если после фильтрации не хватает групп для разбиения.
    """
    working = frame.copy()
    word_counts = working["text"].fillna("").astype(str).map(count_words)
    too_short = word_counts <= 3
    logger.info("Удалено строк с <= 3 словами: %d", int(too_short.sum()))
    working = working.loc[~too_short].reset_index(drop=True)

    # Группа = очищенный текст: именно по нему в v1.0.0 возникала утечка.
    working["_group"] = working["text"].map(clean_text)
    working = working[working["_group"].str.len() > 0].reset_index(drop=True)

    stratum = make_stratum(working)
    n_splits = max(2, round(1 / max(1 - train_ratio, 1e-9)))
    groups = working["_group"].nunique()
    if groups < n_splits:
        raise ValueError(
            f"Для {n_splits}-фолдового разбиения нужно минимум {n_splits} групп, "
            f"а в датасете их {groups}"
        )

    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    train_idx, test_idx = next(
        iter(splitter.split(working, stratum, groups=working["_group"]))
    )

    train = working.iloc[train_idx].drop(columns=["_group"]).reset_index(drop=True)
    test = working.iloc[test_idx].drop(columns=["_group"]).reset_index(drop=True)

    train_groups = set(working["_group"].iloc[train_idx])
    test_groups = set(working["_group"].iloc[test_idx])
    overlap = train_groups & test_groups
    if overlap:  # pragma: no cover - защита от будущих правок
        raise AssertionError(f"Группы пересекаются: {len(overlap)}")

    logger.info(
        "Разбиение: train=%d (%.2f%%), test=%d, групп в обеих частях: %d",
        len(train),
        100 * len(train) / len(working),
        len(test),
        len(overlap),
    )
    return train, test


def load_dataset(path: str | Path, cleaner=None) -> pd.DataFrame:
    """Загружает готовый датасет и добавляет очищенный текст.

    Пропуски в ``text``/``label`` удаляются, метка приводится к ``int``,
    в колонку ``text_clean`` кладётся результат :func:`~fake_detector.data.cleaning.TextCleaner.clean`.
    Строки, у которых после очистки не осталось слов, отбрасываются.

    Args:
        path: Путь к CSV с колонками ``text`` и ``label``.
        cleaner: Экземпляр очистителя; если ``None`` — создаётся по умолчанию.

    Returns:
        DataFrame с добавленной колонкой ``text_clean``.

    Raises:
        KeyError: Если в файле нет колонок ``text`` или ``label``.
    """
    frame = pd.read_csv(path)
    missing = {"text", "label"} - set(frame.columns)
    if missing:
        raise KeyError(f"В {path} нет колонок: {missing}")

    if cleaner is None:
        from fake_detector.data.cleaning import TextCleaner

        cleaner = TextCleaner()

    frame = frame.dropna(subset=["text", "label"]).copy()
    frame["label"] = frame["label"].astype(int)
    frame["text_clean"] = frame["text"].map(cleaner.clean)
    frame = frame[frame["text_clean"].str.len() > 0].reset_index(drop=True)

    logger.info("Загружено %s: %d строк", Path(path).name, len(frame))
    return frame


def describe_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Считает распределение классов по источникам.

    Args:
        frame: Датасет с колонками ``label`` и ``source``.

    Returns:
        Таблица с колонками ``source``, ``real``, ``fake``, ``total`` и строкой ``ALL``.
    """
    counts = frame.groupby("source")["label"].value_counts().unstack(fill_value=0)
    counts = counts.rename(columns={0: "real", 1: "fake"})
    for column in ("real", "fake"):
        if column not in counts.columns:
            counts[column] = 0
    counts["total"] = counts["real"] + counts["fake"]
    counts.loc["ALL"] = counts.sum()
    return counts


def balance_weights(frame: pd.DataFrame) -> np.ndarray:
    """Считает веса классов, обратные их частоте.

    Args:
        frame: Датасет с колонкой ``label``.

    Returns:
        Вектор весов, аналогичный ``class_weight="balanced"``.
    """
    counts = frame["label"].value_counts().to_numpy(dtype=float)
    weights = len(frame) / (len(counts) * np.maximum(counts, 1))
    mapping = dict(zip(frame["label"].value_counts().index, weights, strict=True))
    return frame["label"].map(mapping).to_numpy(dtype=float)
