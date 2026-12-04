"""Проверки сохранённых ноутбуков и файлов посылок.

Данные соревнований в репозиторий не входят (правила Kaggle), поэтому тесты проверяют
сохранённый результат: ноутбук выполнен целиком и по порядку, ошибок нет, ключевые числа на
месте, посылка совпадает по формату с требованиями соревнования. Если данные лежат в `data/`,
дополнительно выполняется повторный запуск и сравнение текстового вывода.
"""

import csv
import json
import os
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = ROOT / "notebooks"

# Ноутбук → (файл посылки, колонки, число строк теста, каталог данных, ожидаемые фрагменты вывода).
CASES = {
    "oil_gas_classification.ipynb": (
        "oil_gas_submission.csv",
        ["index", "Onshore/Offshore"],
        133,
        "oil-gas",
        ["Мягкое голосование трёх моделей", "F1 weighted"],
    ),
    "superconductivity_regression.ipynb": (
        "superconductivity_submission.csv",
        ["index", "critical_temp"],
        4253,
        "superconductivity",
        ["MSE, 5-fold CV", "Лучшая модель:"],
    ),
}

# Признаки локальных путей и следов среды выполнения, которым не место в ноутбуке.
FORBIDDEN = re.compile(r"/home/|/Users/|[A-Z]:\\\\|/mnt/[a-z]/|/content/drive|google\.colab")


def load(name: str) -> dict:
    return json.loads((NOTEBOOKS / name).read_text(encoding="utf-8"))


def text_outputs(nb: dict) -> list[str]:
    """Текстовый вывод всех ячеек кода по порядку (без картинок)."""
    result = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for out in cell.get("outputs", []):
            if out["output_type"] == "stream":
                result.append("".join(out["text"]))
            elif "data" in out and "text/plain" in out["data"]:
                result.append("".join(out["data"]["text/plain"]))
    return result


class SavedNotebookTest(unittest.TestCase):
    def test_executed_in_order_without_errors(self):
        for name in CASES:
            with self.subTest(notebook=name):
                cells = [c for c in load(name)["cells"] if c["cell_type"] == "code"]
                counts = [c["execution_count"] for c in cells]
                self.assertEqual(counts, list(range(1, len(cells) + 1)))
                errors = [o for c in cells for o in c["outputs"] if o["output_type"] == "error"]
                self.assertEqual(errors, [])

    def test_expected_results_present(self):
        for name, (*_, fragments) in CASES.items():
            with self.subTest(notebook=name):
                output = "\n".join(text_outputs(load(name)))
                for fragment in fragments:
                    self.assertIn(fragment, output)

    def test_no_local_paths_or_colab_traces(self):
        for name in CASES:
            with self.subTest(notebook=name):
                raw = (NOTEBOOKS / name).read_text(encoding="utf-8")
                self.assertIsNone(FORBIDDEN.search(raw))
                self.assertNotIn("colab", load(name)["metadata"])

    def test_leaderboard_screenshot_attached(self):
        for name in CASES:
            with self.subTest(notebook=name):
                attachments = [
                    c.get("attachments", {})
                    for c in load(name)["cells"]
                    if c["cell_type"] == "markdown"
                ]
                self.assertTrue(any("leaderboard.png" in a for a in attachments))


class SubmissionFormatTest(unittest.TestCase):
    def test_columns_and_rows(self):
        for submission, columns, rows, *_ in CASES.values():
            with self.subTest(submission=submission):
                with open(ROOT / "submissions" / submission, encoding="utf-8") as f:
                    reader = csv.reader(f)
                    self.assertEqual(next(reader), columns)
                    body = list(reader)
                self.assertEqual(len(body), rows)
                self.assertEqual([int(r[0]) for r in body], list(range(rows)))
                for _, value in body:
                    float(value)

    def test_oil_gas_classes(self):
        with open(ROOT / "submissions" / "oil_gas_submission.csv", encoding="utf-8") as f:
            labels = {row["Onshore/Offshore"] for row in csv.DictReader(f)}
        self.assertLessEqual(labels, {"0", "1", "2"})


@unittest.skipUnless(os.environ.get("RERUN_NOTEBOOKS"), "повторный запуск: RERUN_NOTEBOOKS=1")
class RerunNotebookTest(unittest.TestCase):
    """Выполняет ноутбуки заново и сверяет текстовый вывод с сохранённым."""

    def test_rerun_reproduces_outputs(self):
        import nbformat
        from nbclient import NotebookClient

        for name, (*_, data_dir, _) in CASES.items():
            if not (ROOT / "data" / data_dir).is_dir():
                self.skipTest(f"нет данных в data/{data_dir}/")
            with self.subTest(notebook=name):
                saved = load(name)
                nb = nbformat.read(NOTEBOOKS / name, as_version=4)
                NotebookClient(
                    nb, timeout=3000, resources={"metadata": {"path": str(NOTEBOOKS)}}
                ).execute()
                self.assertEqual(text_outputs(json.loads(nbformat.writes(nb))), text_outputs(saved))


if __name__ == "__main__":
    unittest.main()
