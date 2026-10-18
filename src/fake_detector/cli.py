"""Командный интерфейс: обучение, инференс, сравнение моделей, реестр.

Примеры::

    poetry run python -m fake_detector.cli train --version 1.0.0
    poetry run python -m fake_detector.cli predict "Текст новости"
    poetry run python -m fake_detector.cli predict --file news.txt
    poetry run python -m fake_detector.cli benchmark
    poetry run python -m fake_detector.cli registry list
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from fake_detector.config import Settings, get_settings

logger = logging.getLogger("fake_detector")


def _resolve_model_path(settings: Settings, tag: str | None = None) -> Path:
    """Находит файл модели: по тегу, production-версии или единственной в реестре.

    Args:
        settings: Настройки проекта.
        tag: Явный тег версии; если не передан — берётся production-версия.

    Returns:
        Путь к ``.joblib``-файлу модели.

    Raises:
        FileNotFoundError: Если подходящей версии нет.
    """
    from fake_detector.registry import ModelRegistry

    registry = ModelRegistry(settings.artifacts_dir)
    if tag:
        return registry.artifact_path(tag)

    production = registry.production_tag()
    if production:
        return registry.artifact_path(production)

    versions = registry.versions()
    if len(versions) == 1:
        return registry.artifact_path(versions[0])
    if not versions:
        raise FileNotFoundError(
            "В реестре нет ни одной модели. Обучите командой "
            "`poetry run python -m fake_detector.cli train`."
        )
    raise FileNotFoundError(
        f"В реестре {len(versions)} версий, production не настроен. "
        "Укажите версию явно: --tag <версия> или активируйте её: registry promote <версия>"
    )


def _setup_logging(verbose: bool) -> None:
    """Настраивает базовое логирование в консоль.

    Args:
        verbose: Включить ли уровень DEBUG.
    """
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)-7s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _cmd_train(args: argparse.Namespace) -> int:
    """Обучает модель, печатает отчёт и сохраняет артефакт.

    Args:
        args: Разобранные аргументы CLI.

    Returns:
        Код возврата: ``0`` при успехе, ``1`` при провале порогов качества.
    """
    from fake_detector.config import (
        MIN_TEST_ACCURACY,
        MIN_TEST_F1_FAKE,
        MIN_TEST_MACRO_F1,
    )
    from fake_detector.pipeline import train_model
    from fake_detector.registry import ModelRegistry

    settings = get_settings()
    registry = ModelRegistry(settings.artifacts_dir)
    version = args.version or registry.next_version()

    result = train_model(
        settings=settings,
        model_name=args.model,
        version=version,
    )

    print()
    print(result.report.render())
    print()
    print(f"Порог (подобран на валидации): {result.threshold:.4f}")
    print(f"Val accuracy: {result.validation_accuracy:.3f}")

    path = registry.save(result.predictor, tag=version, promote=False)
    print(f"Артефакт сохранён: {path}")

    checks = {
        "accuracy": MIN_TEST_ACCURACY,
        "macro_f1": MIN_TEST_MACRO_F1,
        "f1_fake": MIN_TEST_F1_FAKE,
    }
    metrics = result.report.metrics.to_dict()
    failed = {
        name: (metrics.get(name, 0.0), limit)
        for name, limit in checks.items()
        if metrics.get(name, 0.0) < limit
    }
    if failed:
        for name, (value, limit) in failed.items():
            logger.error(
                "Порог качества не пройден: %s = %.3f < %.3f", name, value, limit
            )
        logger.error(
            "Качество ниже порогов приёмки — версия %s остаётся в staging, "
            "production не изменён",
            version,
        )
        return 1

    if args.promote:
        registry.promote(version)
        logger.info("Версия %s выкачена в production", version)

    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    """Классифицирует тексты из аргументов или из файла.

    Args:
        args: Разобранные аргументы CLI.

    Returns:
        Код возврата.
    """
    from fake_detector.models.predictor import FakeNewsPredictor

    settings = get_settings()
    path = Path(args.file) if args.file else _resolve_model_path(settings, args.tag)
    predictor = FakeNewsPredictor.load(path)

    if args.file:
        texts = [
            line.strip()
            for line in Path(args.file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        texts = list(args.texts)

    if args.explain:
        for text in texts:
            print(f"\nТекст: {text}")
            print(f"Вердикт: {predictor.predict(text).to_dict()}")
            print("Вклад признаков (слово, вклад):")
            for feature, weight in predictor.explain(text, top_n=args.top_n):
                print(f"  {feature:<30} {weight:+.4f}")
        return 0

    frame = predictor.predict_frame(texts)
    if args.json:
        print(json.dumps(frame.to_dict(orient="records"), ensure_ascii=False, indent=2))
    else:
        print(
            frame[["text", "class_name", "score", "confidence"]].to_string(index=False)
        )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    """Сравнивает несколько моделей на одинаковых данных.

    Args:
        args: Разобранные аргументы CLI.

    Returns:
        Код возврата.
    """
    from fake_detector.pipeline import run_benchmark

    frame = run_benchmark(model_names=tuple(args.models))
    print(frame.to_string(index=False))
    return 0


def _cmd_registry(args: argparse.Namespace) -> int:
    """Управляет реестром версий: list / promote / rollback.

    Args:
        args: Разобранные аргументы CLI.

    Returns:
        Код возврата.
    """
    from fake_detector.registry import ModelRegistry

    settings = get_settings()
    registry = ModelRegistry(settings.artifacts_dir)

    if args.action == "list":
        versions = registry.versions()
        if not versions:
            print("Реестр пуст.")
            return 0
        active = registry.production_tag()
        for tag in versions:
            marker = "*" if tag == active else " "
            print(f"{marker} {tag:20} {registry.created_at(tag)}")
        return 0

    if args.action == "promote":
        if not args.tag:
            print("Укажите тег версии: registry promote <tag>", file=sys.stderr)
            return 1
        registry.promote(args.tag)
        print(f"Версия {args.tag} активирована в production.")
        return 0

    if args.action == "rollback":
        tag = registry.rollback(args.tag)
        print(f"Production откатан на версию {tag}.")
        return 0

    print(f"Неизвестное действие: {args.action}", file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    """Собирает парсер аргументов командной строки.

    Returns:
        Настроенный :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        prog="fake-detector",
        description="Бинарный классификатор фейков: обучение, инференс, реестр моделей.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Подробное логирование"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Обучить модель и сохранить артефакт")
    train.add_argument("--model", default="svm", help="Модель: svm / cnb / lr / sgd")
    train.add_argument("--version", default=None, help="Тег версии для реестра")
    train.add_argument(
        "--promote", action="store_true", help="Сразу выкатить в production"
    )
    train.set_defaults(func=_cmd_train)

    predict = subparsers.add_parser("predict", help="Классифицировать текст")
    predict.add_argument("texts", nargs="*", help="Тексты для классификации")
    predict.add_argument("--file", help="Файл с текстами (по одному в строке)")
    predict.add_argument("--tag", help="Тег версии модели (по умолчанию — production)")
    predict.add_argument("--json", action="store_true", help="Вывод в формате JSON")
    predict.add_argument(
        "--explain", action="store_true", help="Показать вклад признаков"
    )
    predict.add_argument(
        "--top-n", type=int, default=10, help="Сколько признаков показать"
    )
    predict.set_defaults(func=_cmd_predict)

    benchmark = subparsers.add_parser("benchmark", help="Сравнить модели на тесте")
    benchmark.add_argument("--models", nargs="+", default=["svm", "cnb", "lr", "sgd"])
    benchmark.set_defaults(func=_cmd_benchmark)

    registry = subparsers.add_parser("registry", help="Управление версиями модели")
    registry.add_argument("action", choices=["list", "promote", "rollback"])
    registry.add_argument("tag", nargs="?", help="Тег версии")
    registry.set_defaults(func=_cmd_registry)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI.

    Args:
        argv: Аргументы командной строки; ``None`` — из ``sys.argv``.

    Returns:
        Код возврата.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)
    try:
        return int(args.func(args))
    except FileNotFoundError as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        logger.exception("Необработанная ошибка: %s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
