"""Run identical synthetic cases against each notebook's actual metric functions."""
import ast
import json
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent


class RankingTests(unittest.TestCase):
    def test_notebook_metrics(self):
        cases = json.loads((ROOT / "ranking_cases.json").read_text())
        paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.assertGreaterEqual(len(paths), 5)
        for path in paths:
            scope = {"np": np}
            for cell in json.loads(path.read_text())["cells"]:
                source = "".join(cell["source"])
                if cell["cell_type"] != "code" or "def ndcg_at_k(" not in source:
                    continue
                functions = [f for f in ast.parse(source).body
                             if isinstance(f, ast.FunctionDef) and f.name in ("dcg_at_k", "ndcg_at_k")]
                exec(compile(ast.Module(functions, type_ignores=[]), path.name, "exec"), scope)
            for case in cases:
                with self.subTest(path=path.name, case=case["case"]):
                    actual = scope["ndcg_at_k"](case["ranked"], set(case["relevant"]), case["k"])
                    self.assertAlmostEqual(actual, case["expected"])
