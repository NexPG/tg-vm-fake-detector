"""Подставляет результаты из reports/ в README, model_card и EXPLANATION."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def table(results: dict[str, dict], order: list[str]) -> str:
    """Таблица сравнения моделей."""
    lines = [
        "| Модель | Accuracy | Macro-F1 | Weighted-F1 | PR-AUC (fake) | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in order:
        metrics = results[name]["metrics"]
        lines.append(
            f"| {name} | {metrics['accuracy']:.4f} | {metrics['macro_f1']:.4f} | "
            f"{metrics['weighted_f1']:.4f} | {metrics['pr_auc_fake']:.4f} | "
            f"{metrics['roc_auc']:.4f} |"
        )
    return "\n".join(lines)


def confusion_block(results: dict[str, dict], order: list[str]) -> str:
    """Матрицы ошибок с названиями классов."""
    parts: list[str] = []
    for name in order:
        matrix = results[name]["confusion"]
        accuracy = results[name]["metrics"]["accuracy"]
        parts.append(
            f"**{name}** (accuracy {accuracy:.4f})\n\n"
            "| | pred real | pred fake |\n"
            "|---|---:|---:|\n"
            f"| **true real** | {matrix[0][0]} | {matrix[0][1]} |\n"
            f"| **true fake** | {matrix[1][0]} | {matrix[1][1]} |"
        )
    return "\n\n".join(parts)


def per_source_block(result: dict) -> str:
    """Таблица качества по источникам для лучшей модели."""
    lines = [
        "| Источник | N | Accuracy | F1 (fake) |",
        "|---|---:|---:|---:|",
    ]
    for row in result["per_source"]:
        f1 = row["f1_fake"]
        f1_text = "—" if row.get("fake_n", 0) == 0 else f"{f1:.3f}"
        lines.append(
            f"| `{row['source']}` | {row['n']} | {row['accuracy']:.3f} | {f1_text} |"
        )
    return "\n".join(lines)


def error_block(errors: dict) -> tuple[str, str]:
    """Таблица ошибок и краткое описание."""
    fp = [row for row in errors["examples"] if row["type"] == "FP"][:4]
    fn = [row for row in errors["examples"] if row["type"] == "FN"][:4]
    rows = fp + fn
    lines = [
        "| Тип | Текст | Источник | Истина | Прогноз | Скор | Возможная причина |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        text = str(row["text"]).replace("|", "/")[:110]
        reason = (
            "сенсационная/политическая лексика"
            if row["type"] == "FP"
            else "мало контекста или абсурд в правдоподобном стиле"
        )
        lines.append(
            f"| {row['type']} | «{text}» | `{row['source']}` | "
            f"{row['true']} | {row['prediction']} | {row['score']:.3f} | {reason} |"
        )
    first = rows[0] if rows else {}
    example = (
        f"«{first.get('text', '')}» — истина `{first.get('true', '')}`, "
        f"прогноз `{first.get('prediction', '')}`, скор `{first.get('score', '')}` "
        f"(`{first.get('source', '')}`)."
    )
    analysis = "\n".join(lines)
    analysis += (
        "\n\n**Возможные причины.** FP — правдивый текст с сенсационной или "
        "политической лексикой; FN — короткий текст без контекста, машинный "
        "перевод или абсурд в правдоподобном новостном стиле. Ошибки "
        "концентрируются у порога и в слабых доменах (`pubhealth`, `gossipcop`)."
    )
    return analysis, example


def replace(path: Path, mapping: dict[str, str]) -> None:
    """Заменяет все вхождения маркеров в файле."""
    text = path.read_text(encoding="utf-8")
    for marker, value in mapping.items():
        text = text.replace(marker, value)
    path.write_text(text, encoding="utf-8")
    print("updated", path)


def main() -> None:
    """Запускает подстановку."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", default="")
    args = parser.parse_args()

    comparison = json.loads((REPORTS / "model_comparison.json").read_text("utf-8"))
    transformer = json.loads((REPORTS / "transformer_metrics.json").read_text("utf-8"))
    selection = json.loads(
        (ROOT / "configs" / "model_selection.json").read_text("utf-8")
    )
    errors = json.loads((REPORTS / "error_examples.json").read_text("utf-8"))

    order = [name for name in ("LinearSVC", "GRU", "RuBERT") if name in comparison]
    results_table = table(comparison, order)
    confusion = confusion_block(comparison, order)
    best = max(order, key=lambda name: comparison[name]["metrics"]["accuracy"])
    sources = per_source_block(comparison[best])
    error_analysis, error_example = error_block(errors)

    val = {
        "LinearSVC": selection["oof"]["svm"]["accuracy"],
        "GRU": selection["oof"]["rnn"]["accuracy"],
        "RuBERT": transformer["val_accuracy"],
    }
    bot_model = max(val, key=val.get)
    bert_val = f"{transformer['val_accuracy']:.4f}"

    commit = args.commit
    if not commit:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()

    replace(
        ROOT / "README.md",
        {
            "<!-- RESULTS_TABLE -->": results_table,
            "{{BOT_MODEL}}": bot_model,
        },
    )
    replace(
        ROOT / "docs" / "model_card.md",
        {
            "{{BOT_MODEL}}": bot_model,
            "{{BERT_VAL}}": bert_val,
            "{{RESULTS_TABLE}}": results_table,
            "{{CONFUSION}}": confusion,
            "{{PER_SOURCE}}": sources,
        },
    )
    replace(
        ROOT / "docs" / "EXPLANATION.md",
        {
            "{{COMMIT}}": commit,
            "{{RESULTS_TABLE}}": results_table,
            "{{CONFUSION}}": confusion,
            "{{BOT_MODEL}}": bot_model,
            "{{BERT_VAL}}": bert_val,
            "{{ERROR_EXAMPLE}}": error_example,
            "{{ERROR_ANALYSIS}}": error_analysis,
        },
    )
    print("best test model:", best, "| bot model by validation:", bot_model)


if __name__ == "__main__":
    main()
