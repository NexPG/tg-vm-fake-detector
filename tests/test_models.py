"""Тесты порогов, метрик и предиктора."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fake_detector.features.vectorizer import FeatureBundle, build_vectorizers
from fake_detector.models.estimator import build_classifier, get_scores
from fake_detector.models.evaluate import (
    confusion,
    evaluate,
    per_source_report,
    summary_table,
    wilson_interval,
)
from fake_detector.models.predictor import FakeNewsPredictor, scores_to_probabilities
from fake_detector.models.thresholds import (
    best_threshold_by_accuracy,
    threshold_curve,
    threshold_grid,
)

TEXTS = [
    "в рублях падение экономики кризис 2018",
    "правительство утвердило новый закон",
    "ученые открыли вулкан на севере",
    "курс доллара вырос после заседания",
    "на дороге разбили машину",
    "в школе открыли новый класс",
    "взрыв на заводе унёс жизни",
    "выборы прошли с новым результатом",
]
LABELS = [1, 0, 1, 0, 1, 0, 1, 0]


@pytest.fixture(scope="module")
def fitted() -> tuple[FeatureBundle, object, np.ndarray]:
    """Обучает маленькую модель на синтетических данных.

    Returns:
        Кортеж ``(bundle, classifier, scores)``.
    """
    bundle, matrix = FeatureBundle.build(TEXTS)
    classifier = build_classifier("svm", C=1.0)
    classifier.fit(matrix, LABELS)
    scores = get_scores(classifier, bundle.transform(TEXTS))
    return bundle, classifier, np.asarray(scores).ravel()


def test_build_vectorizers_defaults() -> None:
    """Векторизаторы создаются с настройками из конфига."""
    word, char = build_vectorizers()
    assert word.get_params()["ngram_range"] == (1, 2)
    assert char.get_params()["analyzer"] == "char_wb"
    assert word.get_params()["min_df"] == 2


def test_feature_bundle_shape() -> None:
    """Признаки строк столько же, сколько текстов; столбцов — сумма словарей."""
    bundle, matrix = FeatureBundle.build(TEXTS)
    assert matrix.shape[0] == len(TEXTS)
    assert matrix.shape[1] == bundle.feature_count


def test_transform_does_not_refit() -> None:
    """``transform`` не меняет словарь обученных векторизаторов."""
    bundle, _ = FeatureBundle.build(TEXTS)
    before = bundle.feature_count
    bundle.transform(["совершенно новый текст из ниоткуда"])
    assert bundle.feature_count == before


def test_threshold_grid_sorted() -> None:
    """Сетка порогов отсортирована."""
    grid = threshold_grid(np.array([-1.0, 0.0, 1.0, 2.0]))
    assert list(grid) == sorted(grid)


def test_best_threshold_finds_separation() -> None:
    """Порог, разделяющий классы, даёт accuracy 1.0."""
    scores = np.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0])
    labels = np.array([0, 0, 0, 1, 1, 1])
    result = best_threshold_by_accuracy(labels, scores)
    assert result.accuracy == 1.0
    assert -0.5 < result.threshold <= 0.5


def test_threshold_curve_columns() -> None:
    """Кривая порогов содержит accuracy и F1 по обоим классам."""
    frame = threshold_curve(
        np.array(LABELS), np.array([0.1, -0.2, 0.5, -0.4, 0.3, -0.1, 0.9, 0.2])
    )
    assert set(frame.columns) == {"threshold", "accuracy", "f1_fake", "f1_real"}
    assert frame["accuracy"].between(0, 1).all()


def test_wilson_interval_bounds() -> None:
    """Интервал Уилсона лежит в [0, 1] и содержит точку оценки."""
    low, high = wilson_interval(0.75, 1000)
    assert 0 <= low <= 0.75 <= high <= 1


def test_wilson_interval_matches_notebook() -> None:
    """Значения совпадают с расчётом из final_model.ipynb.

    Регрессия на подмену аргументов: раньше функция делила «долю» на
    размер выборки ещё раз и выдавала [0.000, 0.000] вместо [0.744, 0.759].
    """
    low, high = wilson_interval(0.7518, 13_401)
    assert round(low, 3) == 0.744
    assert round(high, 3) == 0.759


def test_wilson_rejects_out_of_range() -> None:
    """Доля вне [0, 1] отвергается, а не молча считается."""
    with pytest.raises(ValueError, match="диапазон"):
        wilson_interval(750, 1000)


def test_wilson_rejects_empty() -> None:
    """Пустая выборка — ошибка, а не деление на ноль."""
    with pytest.raises(ValueError, match="положительным"):
        wilson_interval(0.5, 0)


def test_evaluate_perfect() -> None:
    """На идеальных предсказаниях все метрики равны 1."""
    metrics = evaluate([0, 1, 0, 1], [0, 1, 0, 1])
    assert metrics.accuracy == 1.0
    assert metrics.macro_f1 == 1.0
    assert metrics.f1_fake == 1.0


def test_evaluate_reports_both_classes() -> None:
    """Метрики считаются отдельно для «фейка» и «правды»."""
    metrics = evaluate([0, 0, 1, 1], [0, 1, 1, 0])
    assert 0 <= metrics.recall_fake <= 1
    assert 0 <= metrics.recall_real <= 1
    assert metrics.balanced_accuracy == pytest.approx(
        (metrics.recall_fake + metrics.recall_real) / 2
    )


def test_confusion_layout() -> None:
    """Матрица ошибок имеет порядок [[TN, FP], [FN, TP]]."""
    matrix = confusion([0, 0, 1, 1], [0, 1, 1, 0])
    assert matrix.shape == (2, 2)
    assert matrix[0, 0] == 1
    assert matrix[0, 1] == 1


def test_per_source_report_sorted() -> None:
    """Отчёт по источникам отсортирован по возрастанию точности."""
    frame = pd.DataFrame({"source": ["good", "bad", "mid"]})
    labels = np.array([0, 0, 0])
    predictions = np.array([0, 1, 1])
    report = per_source_report(frame, predictions, labels=labels)
    assert list(report["accuracy"]) == sorted(report["accuracy"])
    assert report.iloc[0]["source"] == "bad"


def test_per_source_report_length_mismatch() -> None:
    """Несовпадение длин меток и предсказаний — понятная ошибка."""
    frame = pd.DataFrame({"source": ["a", "b"]})
    with pytest.raises(ValueError, match="должны совпадать"):
        per_source_report(frame, np.array([0, 1, 0]), labels=np.array([0, 1]))


def test_summary_table_sorted() -> None:
    """Сводная таблица моделей отсортирована по accuracy."""
    good = evaluate([0, 1, 0, 1], [0, 1, 0, 1])
    bad = evaluate([0, 1, 0, 1], [1, 1, 0, 0])
    table = summary_table({"good": good, "bad": bad})
    assert table.index[0] == "good"


def test_scores_to_probabilities_range() -> None:
    """Сигмоида монотонна и лежит в диапазоне [0, 1] без переполнения."""
    probabilities = scores_to_probabilities(np.array([-100.0, 0.0, 100.0]))
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()
    assert probabilities[1] == pytest.approx(0.5)
    # expit не переполняется: не возвращает ровно 0 на больших скорах
    assert probabilities[0] > 0
    assert probabilities[1] < probabilities[2]


def test_build_classifier_unknown() -> None:
    """Неизвестное имя модели даёт понятную ошибку."""
    with pytest.raises(ValueError, match="Неизвестная модель"):
        build_classifier("xgboost")


@pytest.mark.parametrize("name", ["svm", "cnb", "lr", "sgd"])
def test_build_classifier_variants(name: str) -> None:
    """Все поддерживаемые модели создаются."""
    assert build_classifier(name) is not None


def test_get_scores_on_svm(fitted: tuple[FeatureBundle, object, np.ndarray]) -> None:
    """Для LinearSVC доступен ``decision_function``."""
    bundle, classifier, _ = fitted
    scores = get_scores(classifier, bundle.transform(TEXTS))
    assert len(scores) == len(TEXTS)


def test_predictor_single_and_batch(
    fitted: tuple[FeatureBundle, object, np.ndarray],
) -> None:
    """Предиктор работает и с одним текстом, и со списком."""
    bundle, classifier, scores = fitted
    predictor = FakeNewsPredictor(
        classifier,
        bundle,
        best_threshold_by_accuracy(LABELS, scores).threshold,
    )
    single = predictor.predict("в рублях падение экономики кризис")
    assert single.class_name in {"real", "fake", "empty"}
    assert 0.0 <= single.confidence <= 1.0

    batch = predictor.predict(["новость раз", "совершенно другой текст про город"])
    assert len(batch) == 2
    assert [item.text for item in batch] == [
        "новость раз",
        "совершенно другой текст про город",
    ]


def test_predictor_handles_empty_text(
    fitted: tuple[FeatureBundle, object, np.ndarray],
) -> None:
    """Пустые и «мусорные» тексты не роняют батч и получают ``class_name='empty'``."""
    bundle, classifier, _scores = fitted
    predictor = FakeNewsPredictor(classifier, bundle, 0.0)
    results = predictor.predict(["нормальный текст про город", "   ", "!!! 123"])
    assert results[1].class_name == "empty"
    assert results[2].class_name == "empty"
    assert [item.text for item in results] == [
        "нормальный текст про город",
        "   ",
        "!!! 123",
    ]


def test_predictor_empty_list(fitted: tuple[FeatureBundle, object, np.ndarray]) -> None:
    """Пустой список текстов — явная ошибка, а не пустой результат."""
    bundle, classifier, _ = fitted
    predictor = FakeNewsPredictor(classifier, bundle, 0.0)
    with pytest.raises(ValueError, match="Пустой список"):
        predictor.predict([])


def test_predictor_roundtrip(fitted, tmp_path) -> None:
    """Модель переживает сохранение и загрузку без изменения предсказаний."""
    bundle, classifier, _scores = fitted
    predictor = FakeNewsPredictor(
        classifier, bundle, 0.25, metadata={"version": "test"}
    )
    path = predictor.save(tmp_path / "model.joblib")

    restored = FakeNewsPredictor.load(path)
    original = predictor.predict("правительство утвердило новый закон")
    loaded = restored.predict("правительство утвердило новый закон")

    assert original.label == loaded.label
    assert original.score == pytest.approx(loaded.score)
    assert restored.threshold == 0.25
    assert restored.metadata["version"] == "test"


def test_predictor_load_missing(tmp_path) -> None:
    """Загрузка несуществующей модели даёт подсказку с командой обучения."""
    with pytest.raises(FileNotFoundError, match=r"fake_detector\.cli train"):
        FakeNewsPredictor.load(tmp_path / "nope.joblib")


def test_predictor_explain(fitted: tuple[FeatureBundle, object, np.ndarray]) -> None:
    """Объяснение возвращает вклад признаков, отсортированный по модулю."""
    bundle, classifier, _scores = fitted
    predictor = FakeNewsPredictor(classifier, bundle, 0.0)
    explanation = predictor.explain("в рублях падение экономики кризис", top_n=5)
    assert explanation, "объяснение не должно быть пустым"
    assert all(
        isinstance(name, str) and isinstance(weight, float)
        for name, weight in explanation
    )
    weights = [abs(weight) for _, weight in explanation]
    assert weights == sorted(weights, reverse=True)


def test_predict_frame(fitted: tuple[FeatureBundle, object, np.ndarray]) -> None:
    """Пакетный режим возвращает DataFrame нужного размера."""
    bundle, classifier, _ = fitted
    predictor = FakeNewsPredictor(classifier, bundle, 0.0)
    frame = predictor.predict_frame(["текст один", "текст два", "текст три"])
    assert isinstance(frame, pd.DataFrame)
    assert len(frame) == 3
    assert {"label", "class_name", "confidence"} <= set(frame.columns)


def test_evaluate_auc_metrics() -> None:
    """При идеальном разделении ROC-AUC и PR-AUC равны 1."""
    metrics = evaluate(
        [0, 0, 1, 1],
        [0, 0, 1, 1],
        scores=np.array([0.1, 0.2, 0.8, 0.9]),
    )
    assert metrics.roc_auc == pytest.approx(1.0)
    assert metrics.pr_auc_fake == pytest.approx(1.0)
    assert metrics.weighted_f1 == pytest.approx(1.0)


def test_evaluate_without_scores_gives_nan() -> None:
    """Без скоров AUC не считается и остаётся NaN."""
    metrics = evaluate([0, 1, 0, 1], [0, 1, 0, 1])
    assert np.isnan(metrics.roc_auc)
    assert np.isnan(metrics.pr_auc_fake)
    assert metrics.weighted_f1 == pytest.approx(1.0)
