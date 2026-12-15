"""运行 python checks.py，无需安装训练库或下载模型。"""
import ast
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import lab
import run
import served


class LabChecks(unittest.TestCase):
    def test_demo_errors(self):
        _, holdout = lab.datasets()
        counts, errors = lab.score(holdout, lab.HERE / "demo_predictions.jsonl")
        self.assertEqual(counts["应转人工的召回率"], (2, 4))
        self.assertEqual(counts["结构合格"], (5, 6))
        self.assertEqual(set(errors), {"H04", "H05", "H06"})

    def test_training_data_does_not_leak(self):
        train, holdout = lab.datasets()
        for row in train + holdout:
            request = json.loads(served.request_body(row, "test", True))
            self.assertEqual(request["messages"], lab.messages(row))
            self.assertEqual(request["structured_outputs"]["json"], served.SCHEMA)
            self.assertEqual(json.loads(request["messages"][-1]["content"]),
                             {k: row[k] for k in lab.FIELDS})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            holdout[0]["group"] = train[0]["group"]
            for name, row in [("train", train[0]), ("holdout", holdout[0])]:
                (root / f"{name}.jsonl").write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "泄漏"):
                lab.datasets(root)

    def test_invalid_and_missing_predictions_count_as_failures(self):
        _, holdout = lab.datasets()
        bad = dict(holdout[0]["target"], needs_human=0)
        self.assertFalse(lab.valid_shape(bad))
        line = json.dumps({"id": "H01", "raw": json.dumps(bad)})
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.jsonl"
            path.write_text(line, encoding="utf-8")
            counts, errors = lab.score(holdout, path)
            self.assertEqual(counts["结构合格"], (0, len(holdout)))
            self.assertEqual(errors["H02"], "缺少预测")
            path.write_text(line + "\n" + line, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "重复"):
                lab.score(holdout, path)

    def test_mask_boundary_with_fake_ids(self):
        class FakeTokenizer:
            def apply_chat_template(self, chat, tokenize, add_generation_prompt):
                return [3, 5] if add_generation_prompt else [3, 5, 7, 9]

        row = lab.datasets()[0][0]
        ids, labels = run.example(FakeTokenizer(), row)
        self.assertEqual(ids, [3, 5, 7, 9])
        self.assertEqual(labels, [-100, -100, 7, 9])

    def test_prompt_and_categories_match_gateway(self):
        # 解析常量即可，不必安装网关依赖。
        provider = lab.HERE.parent / "app" / "providers.py"
        module = ast.parse(provider.read_text(encoding="utf-8"))
        constants = {node.targets[0].id: node.value for node in module.body
                     if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
        self.assertEqual(ast.literal_eval(constants["SYSTEM_PROMPT"]), lab.SYSTEM_PROMPT)
        self.assertEqual(tuple(ast.literal_eval(constants["CATEGORIES"])), lab.CATEGORIES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
