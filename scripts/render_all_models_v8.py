"""Сводит уже обученные на v8 модели в таблицу, матрицы ошибок и графики.

Скрипт ничего не обучает: берёт готовые отчёты `reports/v8_*.json`.
Матрицы ошибок классических моделей восстанавливаются из precision/recall
на известном тесте v8 (21 234 примера: 12 740 real, 8 494 fake).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
TEST_PATH = ROOT / "data" / "prepared_datasets" / "v8" / "test.csv"

CLASSIC_NAMES = {
    "cnb": ("ComplementNB", "классика"),
    "svm": ("LinearSVC", "классика"),
    "lr": ("LogisticRegression", "классика"),
    "sgd": ("SGDClassifier", "классика"),
}


def load_json(name: str) -> dict:
    """Читает JSON-отчёт из reports/."""
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def test_counts() -> tuple[int, int, int]:
    """Возвращает (n, real, fake) по тесту v8 без загрузки тяжёлых библиотек."""
    real = fake = 0
    with TEST_PATH.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["label"]) == 1:
                fake += 1
            else:
                real += 1
    return real + fake, real, fake


def confusion_from_metrics(n: int, fake: int, metrics: dict) -> list[list[int]]:
    """Восстанавливает TN/FP/FN/TP из precision_fake и recall_fake."""
    real = n - fake
    tp = round(fake * metrics["recall_fake"])
    fn = fake - tp
    fp = round(tp * (1.0 - metrics["precision_fake"]) / metrics["precision_fake"])
    tn = real - fp
    return [[tn, fp], [fn, tp]]


def row_from_metrics(
    model: str,
    family: str,
    metrics: dict,
    confusion: list[list[int]],
    threshold: float | None,
    subset: str | None = None,
) -> dict:
    """Собирает строку таблицы из метрик и матрицы ошибок."""
    return {
        "model": model,
        "family": family,
        "subset": subset,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "precision_fake": metrics["precision_fake"],
        "recall_fake": metrics["recall_fake"],
        "f1_fake": metrics["f1_fake"],
        "pr_auc_fake": metrics["pr_auc_fake"],
        "roc_auc": metrics["roc_auc"],
        "threshold": threshold,
        "confusion": confusion,
    }


def markdown_table(rows: list[dict]) -> list[str]:
    """Формирует markdown-таблицу со всеми метриками."""
    lines = [
        "| Модель | Семейство | Accuracy | Macro-F1 | Weighted-F1 | "
        "Precision (fake) | Recall (fake) | F1 (fake) | PR-AUC (fake) | ROC-AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['family']} | {row['accuracy']:.4f} | "
            f"{row['macro_f1']:.4f} | {row['weighted_f1']:.4f} | "
            f"{row['precision_fake']:.4f} | {row['recall_fake']:.4f} | "
            f"{row['f1_fake']:.4f} | {row['pr_auc_fake']:.4f} | "
            f"{row['roc_auc']:.4f} |"
        )
    return lines


def confusion_markdown(row: dict) -> list[str]:
    """Формирует markdown-таблицу матрицы ошибок."""
    (tn, fp), (fn, tp) = row["confusion"]
    return [
        f"**{row['model']}**",
        "",
        "| | pred real | pred fake |",
        "|---|---:|---:|",
        f"| **true real** | {tn:,} | {fp:,} |".replace(",", " "),
        f"| **true fake** | {fn:,} | {tp:,} |".replace(",", " "),
    ]


def plot_metrics(rows: list[dict]) -> None:
    """Строит столбчатую диаграмму метрик по всем моделям."""
    names = [row["model"] for row in rows]
    metrics = ["accuracy", "macro_f1", "f1_fake", "pr_auc_fake", "roc_auc"]
    labels = ["Accuracy", "Macro-F1", "F1 fake", "PR-AUC fake", "ROC-AUC"]
    x = np.arange(len(names))
    width = 0.15
    fig, ax = plt.subplots(figsize=(13, 5))
    for index, (metric, label) in enumerate(zip(metrics, labels, strict=True)):
        values = [row[metric] for row in rows]
        ax.bar(x + (index - 2) * width, values, width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0.75, 1.0)
    ax.set_ylabel("score")
    ax.set_title("v8 test: all trained models")
    ax.legend(ncol=3, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS / "model_comparison_v8.png", dpi=150)
    plt.close(fig)


def plot_confusions(rows: list[dict]) -> None:
    """Строит сетку матриц ошибок."""
    count = len(rows)
    cols = 3
    grid_rows = (count + cols - 1) // cols
    fig, axes = plt.subplots(grid_rows, cols, figsize=(4 * cols, 3.5 * grid_rows))
    axes_flat = np.array(axes).reshape(-1)
    for axis in axes_flat:
        axis.axis("off")
    for axis, row in zip(axes_flat, rows, strict=False):
        matrix = np.array(row["confusion"])
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(row["model"])
        axis.set_xticks([0, 1])
        axis.set_xticklabels(["real", "fake"])
        axis.set_yticks([0, 1])
        axis.set_yticklabels(["real", "fake"])
        for row_index in range(2):
            for col_index in range(2):
                value = matrix[row_index, col_index]
                axis.text(
                    col_index,
                    row_index,
                    f"{value:,}".replace(",", " "),
                    ha="center",
                    va="center",
                    color="white" if value > matrix.max() / 2 else "black",
                )
    fig.suptitle("Confusion matrices (v8 test, n=21 234)")
    fig.tight_layout()
    fig.savefig(REPORTS / "confusion_matrices_v8.png", dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    """Разбирает аргументы командной строки."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reports-dir",
        default="reports",
        help="каталог с JSON-отчётами v8_* (по умолчанию reports)",
    )
    return parser.parse_args()


def main() -> None:
    """Собирает отчёты по уже обученным моделям v8."""
    global REPORTS
    args = parse_args()
    REPORTS = Path(args.reports_dir)
    if not REPORTS.is_absolute():
        REPORTS = ROOT / REPORTS
    REPORTS.mkdir(parents=True, exist_ok=True)
    n, real, fake = test_counts()
    classic = load_json("v8_classic_metrics.json")
    gru = load_json("v8_gru_metrics.json")
    xlmr = load_json("v8_xlmr_metrics.json")
    ru = load_json("v8_ru_metrics.json")

    rows: list[dict] = []
    for key in ("cnb", "svm", "lr", "sgd"):
        name, family = CLASSIC_NAMES[key]
        data = classic[key]
        confusion = confusion_from_metrics(n, fake, data["metrics"])
        rows.append(
            row_from_metrics(
                name, family, data["metrics"], confusion, data.get("threshold")
            )
        )
    rows.append(
        row_from_metrics(
            "GRU",
            "PyTorch",
            gru["metrics"],
            gru["confusion"],
            gru.get("threshold"),
        )
    )
    rows.append(
        row_from_metrics(
            "XLM-R",
            "трансформер",
            xlmr["test"],
            xlmr["confusion"],
            xlmr.get("threshold"),
        )
    )
    rows.sort(key=lambda item: item["accuracy"], reverse=True)

    ru_n = int(ru["n"])
    # Считаем метки RU прямо по test.csv, чтобы восстановить матрицу ошибок.
    ru_fake = 0
    with TEST_PATH.open(encoding="utf-8", newline="") as handle:
        for item in csv.DictReader(handle):
            if item["lang"] == "ru" and int(item["label"]) == 1:
                ru_fake += 1
    ru_confusion = confusion_from_metrics(ru_n, ru_fake, ru["metrics"])
    ru_row = row_from_metrics(
        "XLM-R (RU)",
        "трансформер",
        ru["metrics"],
        ru_confusion,
        ru.get("threshold"),
        subset="ru",
    )

    payload = {
        "test": {"n": n, "real": real, "fake": fake},
        "models": rows,
        "ru_subset": ru_row,
    }
    (REPORTS / "v8_all_models.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = markdown_table(rows)
    lines += ["", f"XLM-R на русском подмножестве (n={ru_n}):", ""]
    lines += markdown_table([ru_row])
    (REPORTS / "v8_all_models.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    confusion_lines = ["## Матрицы ошибок (тест v8)", ""]
    for row in [*rows, ru_row]:
        confusion_lines += confusion_markdown(row)
        confusion_lines.append("")
    (REPORTS / "v8_confusion_matrices.md").write_text(
        "\n".join(confusion_lines), encoding="utf-8"
    )

    plot_metrics(rows)
    plot_confusions([*rows, ru_row])
    print("saved charts and reports")


if __name__ == "__main__":
    main()
