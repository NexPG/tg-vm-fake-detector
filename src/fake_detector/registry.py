"""Версионирование артефактов модели.

Простой файловый реестр в духе MLflow/DVC: каждая версия — отдельный
``.joblib`` плюс ``.json`` с метаданными. Хватает для учебного проекта
и для демонстрации принципа «модель — версионируемый артефакт», который
нужен для отката в ретрайн-пайплайне.
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from fake_detector.config import get_settings

if TYPE_CHECKING:
    from fake_detector.models.predictor import FakeNewsPredictor

logger = logging.getLogger(__name__)

METADATA_SUFFIX = ".meta.json"
STAGE_FILE = "production.json"
PRODUCTION_STAGE = "production"


class ModelRegistry:
    """Файловый реестр версий модели.

    Example:
        >>> registry = ModelRegistry(Path("artifacts"))
        >>> path = registry.save(predictor, tag="1.0.0", promote=True)
        >>> registry.load("1.0.0")  # doctest: +SKIP
    """

    def __init__(self, root: str | Path | None = None) -> None:
        """Инициализирует реестр.

        Args:
            root: Корневая директория артефактов; по умолчанию ``artifacts/``.
        """
        self.root = Path(root) if root is not None else get_settings().artifacts_dir
        self.root.mkdir(parents=True, exist_ok=True)

    # ── Пути ─────────────────────────────────────────────────────────────────
    def artifact_path(self, tag: str) -> Path:
        """Возвращает путь к артефакту версии.

        Args:
            tag: Тег версии, например ``"1.0.0"``.

        Returns:
            Путь ``<root>/fake_news_detector_<tag>.joblib``.
        """
        return self.root / f"fake_news_detector_{tag}.joblib"

    def metadata_path(self, tag: str) -> Path:
        """Возвращает путь к файлу метаданных версии.

        Args:
            tag: Тег версии.

        Returns:
            Путь ``<root>/fake_news_detector_<tag>.meta.json``.
        """
        return self.artifact_path(tag).with_suffix(METADATA_SUFFIX)

    # ── Запись ───────────────────────────────────────────────────────────────
    def save(
        self,
        predictor: FakeNewsPredictor,
        *,
        tag: str | None = None,
        promote: bool = False,
        extra: dict[str, object] | None = None,
    ) -> Path:
        """Сохраняет модель и метаданные под новым тегом.

        Args:
            predictor: Обученный предиктор.
            tag: Тег версии; по умолчанию — :meth:`next_version`.
            promote: Сделать ли эту версию production-активной.
            extra: Дополнительные поля метаданных.

        Returns:
            Путь к сохранённому артефакту.
        """
        version = tag or self.next_version()
        path = self.artifact_path(version)
        predictor.save(path)

        payload: dict[str, object] = {
            "tag": version,
            "created_at": datetime.now(UTC).isoformat(),
            "stage": PRODUCTION_STAGE if promote else "staging",
            **predictor.metadata,
            **(extra or {}),
        }
        self.metadata_path(version).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        if promote:
            self.promote(version)

        logger.info("Версия %s сохранена: %s", version, path)
        return path

    def promote(self, tag: str) -> Path:
        """Делает версию production-активной.

        Args:
            tag: Тег версии.

        Returns:
            Путь к указателю production-версии.

        Raises:
            FileNotFoundError: Если артефакта такой версии нет.
        """
        if not self.artifact_path(tag).exists():
            raise FileNotFoundError(f"Артефакт версии {tag} не найден")
        pointer = self.root / STAGE_FILE
        pointer.write_text(
            json.dumps(
                {"tag": tag, "promoted_at": datetime.now(UTC).isoformat()},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return pointer

    def rollback(self, tag: str | None = None) -> str:
        """Откатывает production на предыдущую версию.

        Args:
            tag: Версия, на которую нужно откатиться; если не передана —
                берётся предпоследняя по времени создания.

        Returns:
            Тег версии, которая теперь активна.

        Raises:
            ValueError: Если в реестре меньше двух версий.
        """
        versions = sorted(self.versions(), key=self.created_at)
        if len(versions) < 2 and tag is None:
            raise ValueError("Для отката нужно минимум две версии в реестре")

        target = tag or versions[-2]
        logger.info("Откат production: %s", target)
        self.promote(target)
        return target

    def delete(self, tag: str) -> None:
        """Удаляет версию из реестра.

        Args:
            tag: Тег версии.

        Raises:
            ValueError: Если удаляется активная production-версия.
        """
        if tag == self.production_tag():
            raise ValueError("Нельзя удалить активную production-версию")
        self.artifact_path(tag).unlink(missing_ok=True)
        self.metadata_path(tag).unlink(missing_ok=True)
        logger.info("Версия %s удалена", tag)

    # ── Чтение ──────────────────────────────────────────────────────────────
    def versions(self) -> list[str]:
        """Возвращает список всех версий в реестре.

        Returns:
            Отсортированные по времени создания теги версий.
        """
        tags = [
            path.name.split("_")[-1].removesuffix(".joblib")
            for path in self.root.glob("fake_news_detector_*.joblib")
        ]
        return sorted(tags, key=self.created_at)

    def created_at(self, tag: str) -> str:
        """Возвращает ISO-дату создания версии.

        Args:
            tag: Тег версии.

        Returns:
            Дата в ISO-формате; пустая строка, если метаданных нет.
        """
        path = self.metadata_path(tag)
        if not path.exists():
            return ""
        return str(json.loads(path.read_text(encoding="utf-8")).get("created_at", ""))

    def production_tag(self) -> str | None:
        """Возвращает тег активной production-версии.

        Returns:
            Тег версии либо ``None``, если production ещё не настроен.
        """
        pointer = self.root / STAGE_FILE
        if not pointer.exists():
            return None
        return (
            str(json.loads(pointer.read_text(encoding="utf-8")).get("tag", "")) or None
        )

    def metadata(self, tag: str) -> dict[str, object]:
        """Читает метаданные версии.

        Args:
            tag: Тег версии.

        Returns:
            Словарь метаданных.

        Raises:
            FileNotFoundError: Если метаданных нет.
        """
        path = self.metadata_path(tag)
        if not path.exists():
            raise FileNotFoundError(f"Метаданные версии {tag} не найдены: {path}")
        return dict(json.loads(path.read_text(encoding="utf-8")))

    def load(self, tag: str | None = None) -> FakeNewsPredictor:
        """Загружает модель из реестра.

        Args:
            tag: Тег версии; ``None`` — загрузить production-версию.

        Returns:
            Готовый предиктор.

        Raises:
            ValueError: Если production-версия не настроена и тег не передан.
        """
        from fake_detector.models.predictor import FakeNewsPredictor

        target = tag or self.production_tag()
        if not target:
            raise ValueError("Production-версия не настроена, укажите тег явно")
        return FakeNewsPredictor.load(self.artifact_path(target))

    # ── Версии ──────────────────────────────────────────────────────────────
    def next_version(self) -> str:
        """Генерирует следующий тег вида ``20261018-143000``.

        Returns:
            Тег новой версии.
        """
        return datetime.now(UTC).strftime("%Y%m%d-%H%M%S")

    def promote_if_better(
        self,
        candidate_metrics: dict[str, float],
        thresholds: dict[str, float],
    ) -> bool:
        """Промотит production только если кандидат не хуже текущего.

        Проверяются два условия:

        * кандидат проходит минимальные пороги качества;
        * кандидат не хуже метрик текущей production-версии (защита от
          деградации при формально «зелёных», но худших метриках).

        Args:
            candidate_metrics: Метрики новой модели.
            thresholds: Минимально допустимые значения метрик и ключи
                метрик, по которым нельзя деградировать.

        Returns:
            ``True``, если версия промотится, ``False`` — оставлена в staging.
        """
        passed = all(
            candidate_metrics.get(metric, 0.0) >= threshold
            for metric, threshold in thresholds.items()
        )
        if not passed:
            logger.warning(
                "Кандидат не прошёл пороги качества — остаётся в staging: %s",
                thresholds,
            )
            return False

        current = self.production_tag()
        if current:
            try:
                current_metrics = self.metadata(current)
            except FileNotFoundError:
                current_metrics = {}
            regressed = [
                metric
                for metric in thresholds
                if metric in current_metrics
                and candidate_metrics.get(metric, 0.0) < float(current_metrics[metric])
            ]
            if regressed:
                logger.warning(
                    "Кандидат хуже production-версии по метрикам %s — остаётся в staging",
                    regressed,
                )
                return False

        logger.info("Кандидат прошёл проверки — промотим в production")
        return True

    def copy_from(self, source_root: str | Path, tag: str) -> Path:
        """Копирует артефакт из другого реестра (миграция окружений).

        Args:
            source_root: Корень исходного реестра.
            tag: Тег версии.

        Returns:
            Путь к скопированному артефакту в текущем реестре.
        """
        source = Path(source_root) / f"fake_news_detector_{tag}.joblib"
        if not source.exists():
            raise FileNotFoundError(f"Источник не найден: {source}")
        shutil.copy2(source, self.artifact_path(tag))
        return self.artifact_path(tag)
