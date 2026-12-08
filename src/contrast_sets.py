"""Paired behavioural probes. The source text stays fixed within each triplet."""

import re
from decimal import Decimal

from split_audit import surface

# Within each template the first wording is the anchor. The second preserves
# meaning and the third changes it. Neither template is used for training.
TEMPLATES = {
    "money": [
        ("Funding will total ₹1 crore.", "Funding will total ₹10 million.", "Funding will total ₹20 million."),
        ("We earmark Rs. 2 lakh for this measure.", "We earmark ₹200,000 for this measure.",
         "We earmark ₹300,000 for this measure."),
    ],
    "negation": [
        ("We will introduce a public review.", "We shall introduce a public review.",
         "We will not introduce a public review."),
        ("We will publish the findings.", "We will make the findings public.",
         "We will not publish the findings."),
    ],
    "commitment": [
        ("We will provide implementation grants.", "We pledge to provide implementation grants.",
         "We will consider providing implementation grants."),
        ("A monitoring body will be established.", "We will establish a monitoring body.",
         "We will explore establishing a monitoring body."),
    ],
    "deadline": [
        ("We will finish within five years.", "We will finish within 5 years.", "We will finish within 3 years."),
        ("The time limit is two years.", "The time limit is 24 months.", "The time limit is 36 months."),
    ],
    "obligation": [
        ("Institutions may participate.", "Institutions are allowed to participate.",
         "Institutions are required to participate."),
        ("Institutions may report.", "Reporting is optional for institutions.", "Institutions must report."),
    ],
    "scope": [
        ("The scheme covers rural areas only.", "The scheme is restricted to rural areas.",
         "The scheme is restricted to urban areas."),
        ("Coverage extends to every district.", "All districts are covered.", "Only coastal districts are covered."),
    ],
    "beneficiary": [
        ("All farmers are eligible.", "Every farmer qualifies.", "Only small farmers are eligible."),
        ("The benefit is reserved for graduates.", "Only graduates can receive the benefit.",
         "Only school pupils can receive the benefit."),
    ],
}

# This separate, conservative comparator only decides a single aligned slot.
# For example, a ceiling and a payment cannot be equated by a shared currency.
AMOUNT = re.compile(
    r"(?<!\w)(?:₹|rs\.?|rupees)\s*(?P<amount>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*(?P<scale>lakhs?|crores?|million|billion))?(?!\w)"
    r"|(?<!\w)(?P<duration>one|two|three|four|five|six|seven|eight|nine|ten|\d+) "
    r"(?P<unit>months?|years?)\b", re.I)
SCALE = {"": 1, "lakh": 100000, "crore": 10000000, "million": 1000000, "billion": 1000000000}
NUMBERS = "zero one two three four five six seven eight nine ten".split()


def single_slot(text):
    matches = list(AMOUNT.finditer(text))
    if len(matches) != 1:
        return None
    match = matches[0]
    before, after = text[:match.start()], text[match.end():]
    if match["amount"]:
        factor = SCALE[(match["scale"] or "").lower().rstrip("s")]
        value = Decimal(match["amount"].replace(",", "")) * factor
        kind = "rupees"
    else:
        raw = match["duration"].lower()
        value = int(raw) if raw.isdigit() else NUMBERS.index(raw)
        value *= 12 if match["unit"].lower().startswith("year") else 1
        kind = "months"
    context = " ".join((before + " [slot] " + after).casefold().split())
    return kind, context, value


def quantity_decision(first, second):
    a, b = single_slot(first), single_slot(second)
    if not a or not b or a[:2] != b[:2]:
        return "unclear"
    return "same" if a[2] == b[2] else "revised"


def make_contrasts(controls, sources, training):
    """Only use held-out anchors, with no model-based selection."""
    check_templates(training)
    for row in controls:
        yield from edit_anchor(row, sources)


def check_templates(training):
    training_text = "\n".join(surface(r[side + "_text"]) for r in training for side in ("earlier", "later"))
    for family in TEMPLATES.values():
        for triple in family:
            if any(surface(s) in training_text for s in triple):
                raise ValueError("An evaluation template occurs in the training text.")

def edit_anchor(row, sources):
    sid = row["earlier_id"]
    text = sources[sid]["text"].strip().rstrip(".;:") + ". "
    if row["reference"] == "different":
        # Use the original two statements without the older synthetic suffixes.
        yield dict(row, pair_id="distinct-" + sid, category="same_topic_distinct_actions",
                   template="original_texts", probe="minimum_functionality",
                   earlier_text=sources[sid]["text"], later_text=sources[row["later_id"]]["text"],
                   earlier_change="", later_change="", group_id="distinct-" + sid)
        return
    if row["reference"] != "revised":
        return
    families = [row["category"]]
    if row["category"] == "scope":
        families.append("negation")
    if row["category"] == "beneficiary":
        families.append("commitment")
    if row["category"] == "deadline" and not re.search(
            r"₹|\b(?:rs|rupees|crores?|lakhs?|funding|budget|million|billion|allocation)\b", text, re.I):
        families.append("money")
    for family in families:
        for i, (anchor, equivalent, changed) in enumerate(TEMPLATES[family], 1):
            group = f"{family}-{i}-{sid}"
            for probe, ending, label in [
                ("identity", anchor, "same"),
                ("equivalent", equivalent, "same"),
                ("material", changed, "revised"),
            ]:
                yield dict(row, pair_id=group + "-" + probe, group_id=group, template=f"{family}_{i}",
                           probe=probe, category=family, reference=label, earlier_text=text + anchor,
                           later_text=text + ending, earlier_change=anchor, later_change=ending)
