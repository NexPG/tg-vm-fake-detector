"""Собирает таблицу всех испробованных моделей и вставляет её в README."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

START = "<!-- ALL_MODELS_START -->"
END = "<!-- ALL_MODELS_END -->"
ROBUST_START = "<!-- ROBUSTNESS_START -->"
ROBUST_END = "<!-- ROBUSTNESS_END -->"
OOD_START = "<!-- OOD_START -->"
OOD_END = "<!-- OOD_END -->"


def load(name: str) -> dict:
    """Читает JSON из reports, если он есть."""
    path = REPORTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def fmt(value: object) -> str:
    """Форматирует число или прочерк."""
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(number):
        return "—"
    return f"{number:.4f}"


def transformer_validation_row(
    name: str, report: dict, note: str
) -> tuple[str, str, object, object, object, object, str]:
    """Собирает строку валидации для трансформера из JSON-отчёта."""
    history = report.get("history", [])
    macro = max((item.get("val_macro_f1", 0.0) for item in history), default=None)
    return (
        name,
        "трансформер",
        report.get("val_accuracy"),
        macro,
        None,
        None,
        note if report else "не завершено",
    )


def main() -> None:
    """Строит две таблицы: валидация и тест."""
    selection = load("model_selection.json")
    if not selection:
        selection = json.loads(
            (ROOT / "configs" / "model_selection.json").read_text(encoding="utf-8")
        )
    classic = load("classic_models_metrics.json")
    cnn = load("cnn_metrics.json")
    comparison = load("model_comparison.json")
    transformer = load("transformer_metrics.json")
    uncased = load("transformer_uncased_metrics.json")
    conv = load("transformer_rubert_conv_metrics.json")
    modern = load("transformer_modernbert_metrics.json")
    berta = load("transformer_berta_metrics.json")
    para = load("transformer_rubert_para_metrics.json")
    robustness = load("case_robustness.json")
    ood = load("ood_probe.json")
    final = load("final_metrics.json")

    oof = selection.get("oof", {})
    val_rows = [
        (
            "ComplementNB",
            "классика",
            oof.get("cnb", {}).get("accuracy"),
            oof.get("cnb", {}).get("macro_f1"),
            oof.get("cnb", {}).get("f1_fake"),
            oof.get("cnb", {}).get("auc"),
            "быстрый baseline",
        ),
        (
            "LinearSVC",
            "классика",
            oof.get("svm", {}).get("accuracy"),
            oof.get("svm", {}).get("macro_f1"),
            oof.get("svm", {}).get("f1_fake"),
            oof.get("svm", {}).get("auc"),
            "production-компонент",
        ),
        (
            "LogisticRegression",
            "классика",
            oof.get("lr", {}).get("accuracy"),
            oof.get("lr", {}).get("macro_f1"),
            oof.get("lr", {}).get("f1_fake"),
            oof.get("lr", {}).get("auc"),
            "близка к SVC",
        ),
        (
            "SGDClassifier",
            "классика",
            oof.get("sgd", {}).get("accuracy"),
            oof.get("sgd", {}).get("macro_f1"),
            oof.get("sgd", {}).get("f1_fake"),
            oof.get("sgd", {}).get("auc"),
            "быстрее, но шумнее",
        ),
        (
            "CNN",
            "PyTorch",
            oof.get("cnn", {}).get("accuracy"),
            oof.get("cnn", {}).get("macro_f1"),
            oof.get("cnn", {}).get("f1_fake"),
            oof.get("cnn", {}).get("auc"),
            "слабее на коротких текстах",
        ),
        (
            "GRU",
            "PyTorch",
            oof.get("rnn", {}).get("accuracy"),
            oof.get("rnn", {}).get("macro_f1"),
            oof.get("rnn", {}).get("f1_fake"),
            oof.get("rnn", {}).get("auc"),
            "нейросеть для сравнения",
        ),
        (
            "Ансамбль SVM+GRU",
            "ансамбль",
            selection.get("final", {}).get("oof_accuracy"),
            None,
            None,
            None,
            "историческая конфигурация",
        ),
        (
            "RuBERT cased",
            "трансформер",
            transformer.get("val_accuracy"),
            max(
                (
                    item.get("val_macro_f1", 0)
                    for item in transformer.get("history", [])
                ),
                default=None,
            ),
            None,
            None,
            "сильный baseline",
        ),
        (
            "RuBERT uncased",
            "трансформер",
            uncased.get("val_accuracy"),
            max(
                (item.get("val_macro_f1", 0) for item in uncased.get("history", [])),
                default=None,
            ),
            None,
            None,
            "эксперимент: нечувствительна к регистру" if uncased else "обучается",
        ),
        transformer_validation_row(
            "RuBERT conversational", conv, "разговорный русский, Telegram-стиль"
        ),
        transformer_validation_row(
            "RuModernBERT",
            modern,
            "augment both + label smoothing + AdamW",
        ),
        transformer_validation_row("BERTA", berta, "соцсети, augment both"),
        transformer_validation_row(
            "RuBERT + paraphrases",
            para,
            "в боте: устойчива к оформлению",
        ),
    ]

    def validation_table() -> str:
        lines = [
            "| Модель | Семейство | Accuracy | Macro-F1 | F1 (fake) | ROC-AUC | Комментарий |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for name, family, accuracy, macro, f1, auc, note in val_rows:
            lines.append(
                f"| {name} | {family} | {fmt(accuracy)} | {fmt(macro)} | "
                f"{fmt(f1)} | {fmt(auc)} | {note} |"
            )
        return "\n".join(lines)

    test_rows = []
    for key, name, family, note in (
        ("cnb", "ComplementNB", "классика", "быстрый baseline"),
        ("svm", "LinearSVC", "классика", "production-компонент"),
        ("lr", "LogisticRegression", "классика", "близка к SVC"),
        ("sgd", "SGDClassifier", "классика", "быстрее, но шумнее"),
    ):
        metrics = classic.get(key, {}).get("metrics", {})
        test_rows.append((name, family, metrics, note))

    test_rows.append(
        ("CNN", "PyTorch", cnn.get("metrics", {}), "слабее на коротких текстах")
    )
    for key, name, family, note in (
        ("GRU", "GRU", "PyTorch", "нейросеть для сравнения"),
        ("RuBERT", "RuBERT cased", "трансформер", "сильный baseline"),
    ):
        test_rows.append(
            (name, family, comparison.get(key, {}).get("metrics", {}), note)
        )
    test_rows.append(
        (
            "RuBERT uncased",
            "трансформер",
            uncased.get("test", {}),
            "эксперимент: нечувствительна к регистру" if uncased else "обучается",
        )
    )
    for title, report, note in (
        (
            "RuBERT conversational",
            conv,
            "разговорный русский, Telegram-стиль",
        ),
        ("RuModernBERT", modern, "augment both + label smoothing + AdamW"),
        ("BERTA", berta, "соцсети, augment both"),
        (
            "RuBERT + paraphrases",
            para,
            "в боте: устойчива к оформлению",
        ),
    ):
        test_rows.append(
            (
                title,
                "трансформер",
                report.get("test", {}),
                note if report else "не завершено",
            )
        )
    test_rows.append(
        (
            "Ансамбль SVM+GRU",
            "ансамбль",
            {
                "accuracy": final.get("accuracy"),
                "macro_f1": final.get("macro_f1"),
                "f1_fake": final.get("f1_fake"),
            },
            "историческая конфигурация",
        )
    )

    def test_table() -> str:
        lines = [
            "| Модель | Семейство | Accuracy | Macro-F1 | Weighted-F1 | "
            "PR-AUC (fake) | ROC-AUC | F1 (fake) | Комментарий |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        for name, family, metrics, note in test_rows:
            lines.append(
                f"| {name} | {family} | {fmt(metrics.get('accuracy'))} | "
                f"{fmt(metrics.get('macro_f1'))} | {fmt(metrics.get('weighted_f1'))} | "
                f"{fmt(metrics.get('pr_auc_fake'))} | {fmt(metrics.get('roc_auc'))} | "
                f"{fmt(metrics.get('f1_fake'))} | {note} |"
            )
        return "\n".join(lines)

    def robustness_table() -> str:
        lines = [
            "| Модель | Исходный текст | Нижний регистр | Без пунктуации | "
            "Δ регистр | Δ пунктуация |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for title, data in robustness.items():
            variants = data.get("variants", {})
            if not variants:
                continue
            lines.append(
                f"| {title} | {fmt(variants.get('raw', {}).get('accuracy'))} | "
                f"{fmt(variants.get('lower', {}).get('accuracy'))} | "
                f"{fmt(variants.get('no_punct', {}).get('accuracy'))} | "
                f"{fmt(data.get('accuracy_drop_lower'))} | "
                f"{fmt(data.get('accuracy_drop_no_punct'))} |"
            )
        return "\n".join(lines)

    def ood_table() -> str:
        lines = [
            "| Модель | Accuracy | абсурд → «правда» | факт → «фейк» |",
            "|---|---:|---:|---:|",
        ]
        for name, payload in ood.items():
            lines.append(
                f"| {name} | {payload['accuracy']:.3f} | "
                f"{payload['absurd_as_real']} из 12 | {payload['real_as_fake']} из 12 |"
            )
        return "\n".join(lines)

    block = "\n".join(
        [
            START,
            "### Валидация (OOF / grouped holdout)",
            "",
            validation_table(),
            "",
            "> OOF — групповая кросс-валидация внутри train; RuBERT — grouped "
            "holdout 7 658. Тест в выборе не участвовал.",
            "",
            "### Отложенный тест (13 401)",
            "",
            test_table(),
            "",
            "> Все строки — финальная оценка на одном `final_test.csv`. "
            "PR-AUC считается для положительного класса `fake`.",
            END,
        ]
    )

    robust_block = "\n".join(
        [
            ROBUST_START,
            robustness_table(),
            "",
            "> Accuracy на том же тесте, менялся только входной текст. "
            "Δ — падение относительно исходного варианта. Uncased не реагирует "
            "на регистр (Δ = 0), но остаётся чувствительной к пунктуации.",
            ROBUST_END,
        ]
    )

    ood_block = "\n".join(
        [
            OOD_START,
            ood_table(),
            "",
            "> Ручной набор `data/probes/ood_claims.csv`: 12 очевидных абсурдов "
            "и 12 проверяемых фактов. Это диагностика смысла, не тест.",
            OOD_END,
        ]
    )

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if START in readme and END in readme:
        before, rest = readme.split(START, 1)
        _, after = rest.split(END, 1)
        readme = before + block + after
    else:
        readme += "\n\n## 🧪 Все модели, которые пробовали\n\n" + block + "\n"
    if ROBUST_START in readme and ROBUST_END in readme:
        before, rest = readme.split(ROBUST_START, 1)
        _, after = rest.split(ROBUST_END, 1)
        readme = before + robust_block + after
    if OOD_START in readme and OOD_END in readme:
        before, rest = readme.split(OOD_START, 1)
        _, after = rest.split(OOD_END, 1)
        readme = before + ood_block + after
    (ROOT / "README.md").write_text(readme, encoding="utf-8")
    print("README updated")


if __name__ == "__main__":
    main()
