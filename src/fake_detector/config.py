"""Единая конфигурация проекта: пути, константы и параметры модели.

Все «магические числа» из ноутбуков вынесены сюда, чтобы их можно было
переопределить из кода или из переменных окружения, не редактируя модули.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Репозиторий = корень, где лежит pyproject.toml
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Секреты и локальные настройки: .env не коммитится, см. .env.example
load_dotenv(PROJECT_ROOT / ".env")

# ── Метки классов ───────────────────────────────────────────────────────────
LABEL_REAL: int = 0
LABEL_FAKE: int = 1
CLASS_NAMES: dict[int, str] = {LABEL_REAL: "real", LABEL_FAKE: "fake"}
LABEL_NAMES: dict[int, str] = {LABEL_REAL: "правда", LABEL_FAKE: "фейк"}

# ── Воспроизводимость ───────────────────────────────────────────────────────
SEED: int = 42

# ── Лучшие гиперпараметры (подобраны HalvingGridSearchCV, 3 фолда) ──────────
# См. trainer.ipynb: LinearSVC выиграл у CNB/LR/SGD/CNN/GRU на групповой CV.
BEST_C: float = 0.12328467394420659
MAX_ITER: int = 8000
CLASS_WEIGHT: str = "balanced"

# ── TF-IDF ──────────────────────────────────────────────────────────────────
WORD_NGRAM_RANGE: tuple[int, int] = (1, 2)
CHAR_NGRAM_RANGE: tuple[int, int] = (3, 5)
MIN_DF: int = 2
MAX_FEATURES: int = 120_000
SUBLINEAR_TF: bool = True

# ── Порог классификации ─────────────────────────────────────────────────────
# Подобран на валидации; LinearSVC не даёт вероятностей, поэтому метки
# определяются порогом на decision_function (см. models.thresholds).
THRESHOLD_GRID_SIZE: int = 49
THRESHOLD_QUANTILE_RANGE: tuple[float, float] = (0.02, 0.98)

# ── Предобработка текста ────────────────────────────────────────────────────
# Отрицательные частицы сохраняем: «не», «нет», «ни», «без», «нельзя».
# В фейке отрицание — один из самых сильных сигналов.
KEEP_TOKENS: frozenset[str] = frozenset({"не", "нет", "ни", "без", "нельзя"})

STOPWORD_LANGUAGES: tuple[str, ...] = ("russian", "english")
MIN_TOKEN_LEN: int = 2

# ── Разбиение на выборки ────────────────────────────────────────────────────
VAL_SIZE: float = 0.15
N_FOLDS: int = 3
TRAIN_RATIO: float = 0.80
RANDOM_STATE: int = 42

# ── Языки и перевод ─────────────────────────────────────────────────────────
# Поддерживаются русский и английский. Английский текст переводится EN→RU
# той же моделью, которой переводили датасет.
SUPPORTED_LANGUAGES: tuple[str, ...] = ("ru", "en")
TRANSLATION_MODEL: str = "Helsinki-NLP/opus-mt-en-ru"

# ── Гейт чувствительных тем (только инференс, не обучение) ─────────────────
# Готовая русскоязычная модель: 393 класса-комбинации 18 тем.
# Лицензия CC-BY-NC-SA 4.0 — использование в учебном проекте.
GATE_MODEL: str = "apanc/russian-sensitive-topics"
GATE_THRESHOLD: float = 0.25
GATE_BLOCKED_TOPICS: tuple[str, ...] = ("politics", "religion")
GATE_MAPPING_PATH: Path = PROJECT_ROOT / "configs" / "sensitive_topics_id2topic.json"

# ── Порог приёмки качества (используется в ретрайне-пайплайне) ──────────────
# Значения чуть ниже фактических метрик production-компонента LinearSVC
# (0.7517 / 0.7423 / 0.6929). Порог — это «полоса пропуска», а не точное
# значение: падение ниже него означает регрессию и блокирует деплой.
# Модель для бота — RuBERT (0.8363 / 0.8333 / 0.8112 на тесте).
MIN_TEST_ACCURACY: float = 0.74
MIN_TEST_MACRO_F1: float = 0.73
MIN_TEST_F1_FAKE: float = 0.68


def _env_path(name: str, default: Path) -> Path:
    """Возвращает путь из переменной окружения либо значение по умолчанию."""
    raw = os.getenv(name)
    return Path(raw).expanduser().resolve() if raw else default


@dataclass(frozen=True, slots=True)
class Settings:
    """Настройки пайплайна.

    По умолчанию все пути считаются относительно корня репозитория, поэтому
    модули работают одинаково из корня, из ``src/`` и из Jupyter-ноутбука в
    ``code/``. Любой путь можно переопределить через переменные окружения или
    через аргументы конструктора.
    """

    raw_dir: Path = field(
        default_factory=lambda: _env_path(
            "FAKE_DETECTOR_RAW_DIR", PROJECT_ROOT / "data" / "raw_datasets"
        )
    )
    prepared_dir: Path = field(
        default_factory=lambda: _env_path(
            "FAKE_DETECTOR_PREPARED_DIR", PROJECT_ROOT / "data" / "prepared_datasets"
        )
    )
    artifacts_dir: Path = field(
        default_factory=lambda: _env_path(
            "FAKE_DETECTOR_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"
        )
    )
    reports_dir: Path = field(
        default_factory=lambda: _env_path(
            "FAKE_DETECTOR_REPORTS_DIR", PROJECT_ROOT / "reports"
        )
    )

    seed: int = SEED
    best_c: float = BEST_C

    train_filename: str = "final_train.csv"
    test_filename: str = "final_test.csv"

    # Имена исходных сырых датасетов (RU).
    ru_raw_files: dict[str, str] = field(
        default_factory=lambda: {
            "panorama": "metatable.csv",
            "nplus1": "newmetadata.csv",
            "danya": "train.tsv",
            "test_stances": "test_stances_unlebeledb.csv",
            "train_stances": "train_stances.csv",
        }
    )

    # Имена исходных сырых датасетов (EN).
    en_raw_files: dict[str, str] = field(
        default_factory=lambda: {
            "gossipcop_fake": "gossipcop_fake_en.csv",
            "gossipcop_real": "gossipcop_real_en.csv",
            "pubhealth_train": "train_en.tsv",
            "pubhealth_dev": "dev_en.tsv",
            "pubhealth_test": "test_en.tsv",
            "sarcasm": "Sarcasm_Headlines_Dataset_v2_en.json",
        }
    )

    def __post_init__(self) -> None:
        """Создаёт выходные директории, если их ещё нет."""
        for directory in (self.prepared_dir, self.artifacts_dir, self.reports_dir):
            directory.mkdir(parents=True, exist_ok=True)

    # ── Производные пути ────────────────────────────────────────────────────
    @property
    def train_path(self) -> Path:
        """Путь к обучающей выборке."""
        return self.prepared_dir / self.train_filename

    @property
    def test_path(self) -> Path:
        """Путь к тестовой выборке."""
        return self.prepared_dir / self.test_filename

    def dataset_path(self, filename: str) -> Path:
        """Путь к произвольному файлу в каталоге подготовленных данных.

        Args:
            filename: Имя файла, например ``"ru_dataset.csv"``.

        Returns:
            Абсолютный путь к файлу в :attr:`prepared_dir`.
        """
        return self.prepared_dir / filename

    def raw_path(self, filename: str) -> Path:
        """Путь к файлу в каталоге сырых данных.

        Args:
            filename: Имя файла, например ``"metatable.csv"``.

        Returns:
            Абсолютный путь к файлу в :attr:`raw_dir`.
        """
        return self.raw_dir / filename


def get_settings(**overrides: object) -> Settings:
    """Собирает :class:`Settings` с необязательными переопределениями.

    Args:
        **overrides: Поля dataclass, которые нужно переопределить.

    Returns:
        Готовый объект настроек.
    """
    return Settings(**overrides)  # type: ignore[arg-type]
