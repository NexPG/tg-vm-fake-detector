"""Тесты реестра версий моделей."""

from __future__ import annotations

import pytest

from fake_detector.registry import ModelRegistry


class StubPredictor:
    """Заглушка предиктора для тестов реестра.

    Нужна, потому что реестру всё равно, что именно сохранять: проверяется
    работа версионирования, а не модель.
    """

    def __init__(self, version: str = "0.0.0", accuracy: float = 0.75) -> None:
        self.metadata = {"version": version, "accuracy": accuracy}

    def save(self, path) -> object:
        """Создаёт файл-заглушку вместо артефакта joblib."""
        path.write_text(f"stub:{self.metadata['version']}", encoding="utf-8")
        return path


@pytest.fixture
def registry(tmp_path) -> ModelRegistry:
    """Создаёт пустой реестр во временной директории.

    Args:
        tmp_path: Временная директория pytest.

    Returns:
        Готовый :class:`ModelRegistry`.
    """
    return ModelRegistry(tmp_path / "artifacts")


def test_starts_empty(registry: ModelRegistry) -> None:
    """Новый реестр не содержит версий и не имеет production-тега."""
    assert registry.versions() == []
    assert registry.production_tag() is None


def test_save_creates_files(registry: ModelRegistry) -> None:
    """Сохранение создаёт артефакт и файл метаданных."""
    registry.save(StubPredictor("1.0.0"), tag="1.0.0")
    assert registry.artifact_path("1.0.0").exists()
    assert registry.metadata_path("1.0.0").exists()
    assert registry.metadata("1.0.0")["tag"] == "1.0.0"


def test_promote_sets_tag(registry: ModelRegistry) -> None:
    """Promotion записывает указатель production-версии."""
    registry.save(StubPredictor("1.0.0"), tag="1.0.0")
    registry.promote("1.0.0")
    assert registry.production_tag() == "1.0.0"
    assert registry.metadata("1.0.0")["stage"] == "staging"


def test_promote_missing(registry: ModelRegistry) -> None:
    """Promotion несуществующей версии — понятная ошибка."""
    with pytest.raises(FileNotFoundError):
        registry.promote("9.9.9")


def test_rollback_previous(registry: ModelRegistry) -> None:
    """Откат возвращает предыдущую версию, а не текущую."""
    registry.save(StubPredictor("1.0.0"), tag="1.0.0")
    registry.save(StubPredictor("1.1.0"), tag="1.1.0")
    registry.promote("1.1.0")

    assert registry.rollback() == "1.0.0"
    assert registry.production_tag() == "1.0.0"


def test_rollback_needs_two_versions(registry: ModelRegistry) -> None:
    """Откат при одной версии и без явного тега — ошибка."""
    registry.save(StubPredictor("1.0.0"), tag="1.0.0")
    with pytest.raises(ValueError, match="минимум две версии"):
        registry.rollback()


def test_delete_removes_version(registry: ModelRegistry) -> None:
    """Удаление убирает и артефакт, и метаданные."""
    registry.save(StubPredictor("1.0.0"), tag="1.0.0")
    registry.delete("1.0.0")
    assert registry.versions() == []


def test_cannot_delete_production(registry: ModelRegistry) -> None:
    """Активную production-версию удалить нельзя."""
    registry.save(StubPredictor("1.0.0"), tag="1.0.0")
    registry.promote("1.0.0")
    with pytest.raises(ValueError, match="production"):
        registry.delete("1.0.0")


def test_promote_if_better_passes(registry: ModelRegistry) -> None:
    """Кандидат, проходящий пороги и не хуже текущего, промотится."""
    assert registry.promote_if_better({"accuracy": 0.80}, {"accuracy": 0.74}) is True


def test_promote_if_better_fails_threshold(registry: ModelRegistry) -> None:
    """Кандидат ниже порога качества остаётся в staging."""
    assert registry.promote_if_better({"accuracy": 0.50}, {"accuracy": 0.74}) is False


def test_promote_if_better_no_regression(registry: ModelRegistry) -> None:
    """Кандидат, уступающий текущей версии, не выкатывается."""
    registry.save(StubPredictor("1.0.0", accuracy=0.75), tag="1.0.0")
    registry.promote("1.0.0")
    registry.save(StubPredictor("1.1.0", accuracy=0.70), tag="1.1.0")

    assert registry.promote_if_better({"accuracy": 0.70}, {"accuracy": 0.60}) is False
    assert registry.promote_if_better({"accuracy": 0.76}, {"accuracy": 0.60}) is True


def test_next_version_format(registry: ModelRegistry) -> None:
    """Авто-тег версии содержит только цифры и дефисы."""
    tag = registry.next_version()
    assert tag.replace("-", "").isdigit()


def test_load_without_production(registry: ModelRegistry) -> None:
    """Загрузка без production-тега требует явного указания версии."""
    registry.save(StubPredictor("1.0.0"), tag="1.0.0")
    with pytest.raises(ValueError, match="не настроена"):
        registry.load()
