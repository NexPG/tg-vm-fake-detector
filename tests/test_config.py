"""Тесты конфигурации и граничных случаев пайплайна."""

from __future__ import annotations

from pathlib import Path

from fake_detector.config import (
    BEST_C,
    LABEL_FAKE,
    LABEL_REAL,
    PROJECT_ROOT,
    Settings,
    get_settings,
)


def test_labels_are_binary() -> None:
    """Метки классов — это ровно 0 и 1."""
    assert LABEL_REAL == 0
    assert LABEL_FAKE == 1


def test_project_root_contains_pyproject() -> None:
    """Корень проекта вычисляется верно (важно для относительных путей)."""
    assert (PROJECT_ROOT / "pyproject.toml").exists()


def test_settings_create_directories(tmp_path: Path) -> None:
    """Настройки создают выходные директории."""
    settings = Settings(
        prepared_dir=tmp_path / "prepared",
        artifacts_dir=tmp_path / "artifacts",
        reports_dir=tmp_path / "reports",
    )
    assert settings.artifacts_dir.is_dir()
    assert settings.reports_dir.is_dir()


def test_settings_paths_are_under_root(tmp_path: Path) -> None:
    """Производные пути лежат внутри заданных директорий."""
    prepared = tmp_path / "prepared"
    settings = Settings(
        prepared_dir=prepared,
        artifacts_dir=tmp_path / "a",
        reports_dir=tmp_path / "r",
    )
    assert settings.train_path.parent == prepared
    assert settings.test_path.parent == prepared


def test_get_settings_defaults() -> None:
    """Фабрика настроек отдаёт рабочие значения по умолчанию."""
    settings = get_settings()
    assert settings.seed == 42
    assert settings.best_c == BEST_C


def test_best_c_is_valid() -> None:
    """Подобранный гиперпараметр лежит в разумных пределах."""
    assert 0 < BEST_C < 1
