"""Тесты работы с датасетами и разбиением."""

from __future__ import annotations

import pandas as pd
import pytest

from fake_detector.data.datasets import (
    count_words,
    describe_dataset,
    load_dataset,
    make_stratum,
    pack,
    split_train_test,
)

WORDS = [
    "весна",
    "лето",
    "осень",
    "зима",
    "понедельник",
    "вторник",
    "среда",
    "четверг",
    "пятница",
    "суббота",
]


@pytest.fixture
def sample_frame() -> pd.DataFrame:
    """Возвращает небольшой синтетический датасет.

    Returns:
        DataFrame с 40 строками, 4 источниками и сбалансированными метками.
        Каждый текст уникален и после очистки (числа очистка выбрасывает,
        поэтому в тексте стоят разные слова, а не номера).
    """
    rows = []
    for source in ["a", "b", "c", "d"]:
        for index, word in enumerate(WORDS):
            rows.append(
                {
                    "text": f"источник {source} сообщает новость {word} про событие",
                    "label": index % 2,
                    "source": source,
                }
            )
    return pd.DataFrame(rows)


def test_count_words() -> None:
    """Считаются слова, пунктуация и числа игнорируются."""
    assert count_words("Привет, мир! 123") == 2
    assert count_words("") == 0
    assert count_words(None) == 0


def test_pack_drops_empty(sample_frame: pd.DataFrame) -> None:
    """``pack`` убирает пустые тексты и приводит метки к int."""
    text = pd.Series(["нормальный текст", "   ", "nan", "ещё текст"])
    label = pd.Series([1, 0, 0, 0])
    result = pack(text, label, "src")
    assert len(result) == 2
    assert result["label"].dtype.kind in "iu"
    assert result["source"].eq("src").all()


def test_pack_adds_orig_lang(sample_frame: pd.DataFrame) -> None:
    """Колонка ``orig_lang`` появляется, только если её передали."""
    text = pd.Series(["текст"])
    label = pd.Series([0])
    assert "orig_lang" not in pack(text, label, "src").columns
    assert "orig_lang" in pack(text, label, "src", orig_lang="ru").columns


def test_make_stratum(sample_frame: pd.DataFrame) -> None:
    """Страта содержит и метку, и источник."""
    stratum = make_stratum(sample_frame)
    assert stratum.iloc[0] == "0|||a"


def test_make_stratum_requires_columns() -> None:
    """Без колонок ``label``/``source`` выбрасывается ``KeyError``."""
    with pytest.raises(KeyError):
        make_stratum(pd.DataFrame({"text": ["a"]}))


def test_split_is_deterministic(sample_frame: pd.DataFrame) -> None:
    """Одинаковый seed даёт одинаковое разбиение."""
    train_1, test_1 = split_train_test(sample_frame, random_state=42)
    train_2, test_2 = split_train_test(sample_frame, random_state=42)
    pd.testing.assert_frame_equal(train_1, train_2)
    pd.testing.assert_frame_equal(test_1, test_2)


def test_split_ratio(sample_frame: pd.DataFrame) -> None:
    """Доля обучающей выборки примерно соответствует заданной."""
    train, test = split_train_test(sample_frame, train_ratio=0.8)
    assert abs(len(train) / len(sample_frame) - 0.8) < 0.05
    assert len(train) + len(test) == len(sample_frame)


def test_split_keeps_all_sources(sample_frame: pd.DataFrame) -> None:
    """Стратификация не даёт источнику целиком уйти в одну выборку."""
    train, test = split_train_test(sample_frame)
    assert set(train["source"]) == set(test["source"]) == {"a", "b", "c", "d"}


def test_split_does_not_leak_duplicate_texts(sample_frame: pd.DataFrame) -> None:
    """Одинаковые тексты не попадают одновременно в train и test."""
    frame = pd.concat([sample_frame, sample_frame], ignore_index=True)
    train, test = split_train_test(frame)
    assert not (set(train["text"]) & set(test["text"]))


def test_split_drops_short_texts(sample_frame: pd.DataFrame) -> None:
    """Тексты короче трёх слов не попадают в выборки."""
    frame = pd.concat(
        [
            sample_frame,
            pd.DataFrame([{"text": "два слова", "label": 1, "source": "a"}] * 10),
        ],
        ignore_index=True,
    )
    train, test = split_train_test(frame)
    assert not (train["text"] == "два слова").any()
    assert not (test["text"] == "два слова").any()


def test_describe_dataset(sample_frame: pd.DataFrame) -> None:
    """Сводка содержит разбивку по источникам и строку ALL."""
    table = describe_dataset(sample_frame)
    assert "ALL" in table.index
    assert int(table.loc["ALL", "total"]) == len(sample_frame)


def test_load_dataset_requires_columns(tmp_path) -> None:
    """Датасет без колонок ``text``/``label`` отвергается."""
    path = tmp_path / "bad.csv"
    pd.DataFrame({"foo": [1]}).to_csv(path, index=False)
    with pytest.raises(KeyError):
        load_dataset(path)


def test_load_dataset_adds_clean_column(tmp_path) -> None:
    """Загрузка добавляет колонку ``text_clean`` и чистит текст."""
    path = tmp_path / "data.csv"
    pd.DataFrame(
        {
            "text": ["<b>Привет</b> мир", "   ", "нормальный текст"],
            "label": [1, 0, 0],
        }
    ).to_csv(path, index=False)
    frame = load_dataset(path)
    assert "text_clean" in frame.columns
    assert len(frame) == 2  # пустая строка отброшена
    assert frame["text_clean"].iloc[0] == "привет мир"
