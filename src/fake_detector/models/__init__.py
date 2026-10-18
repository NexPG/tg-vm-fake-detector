"""Слой моделей: обучение, подбор порога, оценка и инференс."""

from fake_detector.models.estimator import build_classifier, get_scores
from fake_detector.models.evaluate import (
    ClassificationMetrics,
    evaluate,
    per_source_report,
    summary_table,
)
from fake_detector.models.thresholds import (
    ThresholdResult,
    best_threshold_by_accuracy,
    threshold_curve,
)

__all__ = [
    "ClassificationMetrics",
    "ThresholdResult",
    "best_threshold_by_accuracy",
    "build_classifier",
    "evaluate",
    "get_scores",
    "per_source_report",
    "summary_table",
    "threshold_curve",
]
