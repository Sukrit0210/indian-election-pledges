"""Offline tests for the matched study. No transformer or project data required."""
from pathlib import Path
import sys
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from contrast_sets import TEMPLATES, check_templates
from natural_mining import decide, mine
from retrieval_forecast import bootstrap
from rule_holdout import binary_metrics
from shortcut_analysis import at_threshold, naive_rule
from training_design import variant_rows, arms


class StudyTests(unittest.TestCase):
    def test_unit_conversion_and_changed_quantities(self):
        self.assertEqual(decide("Pay ₹1 crore", "Pay ₹10 million")[0], "same")
        self.assertEqual(decide("Pay ₹2 lakh", "Pay ₹200,000")[0], "same")
        self.assertEqual(decide("Pay ₹6,000 per year", "Pay ₹10,000 per year")[0], "revised")
        self.assertEqual(decide("Finish in five years", "Finish in 60 months")[0], "same")
        self.assertEqual(decide("Raise by 5 percent", "Raise by 8%")[0], "revised")

    def test_ambiguity(self):
        for a,b in [("Income ₹10,000","Benefit ₹20,000"),("Act of 2014","Act of 2019"),
                    ("Pay ₹1 for 3 years","Pay ₹2 for 3 years"),("Cut by 5%", "Cut by 500%")]:
            self.assertEqual(decide(a,b)[0],"uncertain")

    def test_source_boundary_and_abstention(self):
        sources = {}
        for sid,year,party,amount in [("a",2014,"P",1),("b",2019,"P",2),("c",2024,"Q",3),("d",2024,"P",4)]:
            sources[sid] = dict(party=party,year=str(year),text=f"We will provide ₹{amount} to each student.",
                                review_flags="",word_count="7",document_id=sid,page="1")
        votes = {s:dict(weak_label="abstain" if s=="d" else "pledge") for s in sources}
        rows = mine(sources,votes)
        self.assertEqual({(r["earlier_id"],r["later_id"],r["reference"]) for r in rows},
                         {("a","b","revised"),("b","d","uncertain")})

    def test_digit_shortcut(self):
        self.assertEqual(naive_rule("₹1 crore","₹10 million"),"revised")
        self.assertEqual(naive_rule("may report","must report"),"same")

    def test_matched_arms_and_heldout_templates(self):
        base = [dict(source_a="a",source_b="a",origin="controlled_scope",label=label,
                     earlier_text="Area A",later_text=text) for label,text in [("same","Area A"),("revised","Area B")]]
        sources = {"a":{"text":"We will introduce a new programme."}}
        for arm in arms("temporal"):
            edited = list(variant_rows(base,sources,arm))
            self.assertEqual([(r["label"],r["source_a"]) for r in edited],[("same","a"),("revised","a")])
            check_templates(edited)
        with self.assertRaises(ValueError):
            check_templates([dict(earlier_text=TEMPLATES["money"][0][0],later_text="x")])

    def test_threshold_uses_decisive_references_only(self):
        row=dict(reference="revised",p_revised=.65,p_same=.25,p_different=.10)
        result=at_threshold([row,dict(row,reference="uncertain")],.65)
        self.assertEqual((result["scored"],result["answered"],result["correct"]),(1,1,1))
        self.assertEqual(at_threshold([row],.7)["selective_agreement"],"")
        self.assertEqual(at_threshold([],.65)["coverage"],"")

    def test_filtered_queries_and_cluster_intervals(self):
        rows = [dict(party="P",rank=1),dict(party="Q",rank=0)]
        values,lo,hi = bootstrap(rows)
        self.assertTrue(np.allclose(values,.5))
        self.assertTrue(np.all(lo<=values) and np.all(values<=hi))
        self.assertEqual(bootstrap(rows[:1])[1],[""]*5)

    def test_binary_support(self):
        values = [("pledge","non_pledge"),("non_pledge","non_pledge")]
        result = binary_metrics(values)
        self.assertEqual(result["pledge_precision"],"")
        self.assertEqual(result["pledge_recall"],0)


if __name__ == "__main__":
    unittest.main()
