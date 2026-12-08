"""Small offline checks. No model downloads, project outputs or training."""

import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from contrast_sets import TEMPLATES, quantity_decision
from diagnostic_data import SEEDS, valid_result
from seed_metrics import paired_checks, relation_metrics, summarize

prep = importlib.import_module("17_prepare_diagnostics")


class DiagnosticTests(unittest.TestCase):
    def test_indian_units_and_durations(self):
        for family in ["money", "deadline"]:
            for original, equivalent, changed in TEMPLATES[family]:
                self.assertEqual(quantity_decision(original, equivalent), "same")
                self.assertEqual(quantity_decision(original, changed), "revised")

    def test_different_numeric_roles_abstain(self):
        self.assertEqual(quantity_decision("Income ceiling ₹10,000", "Payment ₹15,000"), "unclear")
        self.assertEqual(quantity_decision("Pay ₹5 for 2 years", "Pay ₹10 for 2 years"), "unclear")

    def test_rule_conflicts(self):
        check = lambda s: prep.vote_info({"rules": s})[1]
        self.assertEqual(check("party_action|past_record"), "conflict")
        self.assertEqual(check("party_action|action_bullet"), "overlap")
        self.assertEqual(check("abstain_other_party"), "guarded")
        self.assertEqual(check("no_vote"), "no_vote")

    def test_revision_metrics(self):
        rows = [dict(reference=a, prediction=b) for a, b in
                [("same", "same"), ("revised", "unclear"), ("different", "different"), ("uncertain", "revised")]]
        result = relation_metrics(rows)
        self.assertEqual(result["scored"], 3)
        self.assertAlmostEqual(result["macro_f1"], 2/3)
        self.assertEqual(result["revised_recall"], 0)
        self.assertEqual(result["revised_precision"], "")
        self.assertEqual(relation_metrics(rows[:2])["macro_f1"], "")

    def test_probability_increase_is_not_a_correct_switch(self):
        rows = [dict(dataset="contrasts", group_id="a", category="money", template="one",
                     probe=p, prediction="same", p_revised=v)
                for p, v in [("identity", .01), ("equivalent", .02), ("material", .08)]]
        result = next(paired_checks(rows))
        self.assertEqual(result["probability_increased"], 1)
        self.assertEqual(result["correct_switch"], 0)
        self.assertEqual(result["preserved_same"], 1)
        with self.assertRaises(ValueError):
            list(paired_checks(rows[:-1]))

    def test_seed_summary_and_missing_seed(self):
        runs = [dict(seed=s, value=v) for s, v in zip(SEEDS, [1, 2, 3, "", ""], strict=True)]
        row = next(summarize(runs, [], [], ["value"]))
        self.assertEqual((row["value_mean"], row["value_sd"], row["value_n"]), (2, 1, 3))
        with self.assertRaises(ValueError):
            list(summarize(runs[:-1], [], [], ["value"]))

    def test_resume_detects_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seed_1.csv"
            path.write_bytes(b"sample")
            path.with_suffix(".json").write_text(json.dumps(dict(
                seed=1, inputs="key", sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
            self.assertTrue(valid_result(path, "key", 1))
            self.assertFalse(valid_result(path, "other", 1))
            path.write_bytes(b"incomplete")
            self.assertFalse(valid_result(path, "key", 1))


if __name__ == "__main__":
    unittest.main()
