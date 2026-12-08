"""Mine adjacent same-party texts without using retrieval ranks or model predictions."""
from collections import defaultdict
from decimal import Decimal
import re

from common import key, write
from contrast_sets import NUMBERS, SCALE
from diagnostic_data import DEST

# Dates and untyped numbers are candidates for inspection only.
VALUE = r"(?:\d+(?:,\d+)*(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)"
MEASURE = re.compile(
    r"(?<!\w)(?P<currency>₹|rs\.?\s*|rupees\s+)?\s*(?P<number>" + VALUE + r")"
    r"(?:\s*(?P<scale>lakhs?|crores?|million|billion))?"
    r"(?:\s*(?P<unit>%|per\s*cent|months?|years?|days?|seats?|jobs?|houses?|schools?|hospitals?|villages?))?(?!\w)", re.I)
FIELDS = ["pair_id","earlier_id","later_id","party","year","earlier_document","earlier_page",
          "later_document","later_page","earlier_text","later_text","earlier_change","later_change",
          "category","reference","reason","both_weak_pledges"]


def normalize(text):
    text = re.sub(r"(?<=\d),(?=\d)", "", text.casefold())
    text = re.sub(r"\b(?:rs\.?|rupees)\s*(?=\d)", "₹", text)
    text = re.sub(r"\bper\s*cent\b", "%", text)
    # Preserve decimal points, currency, percentages, signs and other tokens.
    return " ".join(re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+|[₹%+\-<>/=]", text))


def quantity(match):
    digits = match["number"].lower().replace(",", "")
    n = Decimal(NUMBERS.index(digits)) if digits in NUMBERS else Decimal(digits)
    n *= SCALE[(match["scale"] or "").lower().rstrip("s")]
    unit = re.sub(r"\s+", "", (match["unit"] or "").lower()).rstrip("s")
    if match["currency"]:
        return ("rupees" if not unit else "ambiguous"), n
    if unit == "year":
        return "month", n*12
    if unit in ("percent", "%"):
        return "percent", n
    return unit or "untyped", n


def masked(text):
    matches = list(MEASURE.finditer(text))
    parts, values = [], []
    pos = 0
    for m in matches:
        kind, value = quantity(m)
        parts.extend([normalize(text[pos:m.start()]), "slot_" + kind])
        values.append((kind, value, m.group().strip()))
        pos = m.end()
    parts.append(normalize(text[pos:]))
    return " ".join(p for p in parts if p), values


def decide(a, b):
    if normalize(a) == normalize(b):
        return "same", "text_repeat"
    left, x = masked(a)
    right, y = masked(b)
    if left != right or len(x) != 1 or len(y) != 1:
        return "uncertain", "multiple_or_unaligned"
    kind, before, _ = x[0]
    after = y[0][1]
    if kind in {"untyped", "ambiguous"} or (kind == "percent" and max(before, after) > 100):
        return "uncertain", "unsupported_quantity"
    return ("same", "equivalent_quantity") if before == after else ("revised", "quantity_change")


def mine(sources, scores):
    index = defaultdict(list)
    candidates = []
    for sid, r in sources.items():
        if "possible_heading" in r["review_flags"] or int(r["word_count"]) < 5:
            continue
        text = r["text"]
        shape, values = masked(text)
        if len([t for t in shape.split() if not t.startswith("slot_")]) < 4:
            continue
        group = r["party"], int(r["year"])
        index[group, "surface", normalize(text)].append(sid)
        if values:
            index[group, "masked", shape].append(sid)
    seen = set()
    for ((party, year), kind, shape), later in sorted(index.items()):
        for b in later:
            for a in index.get(((party, year-5), kind, shape), []):
                if (a, b) in seen:
                    continue
                seen.add((a,b))
                first, last = sources[a], sources[b]
                label, reason = decide(first["text"], last["text"])
                both = all(scores[s]["weak_label"] == "pledge" for s in (a,b))
                row = dict(pair_id=key(b,a), earlier_id=a, later_id=b, party=party, year=str(year),
                           category=reason, reference=label if both else "uncertain",
                           reason=reason if both else "insufficient_pledge_evidence", both_weak_pledges=int(both))
                for side, source in [("earlier", first), ("later", last)]:
                    row[side+"_document"] = source["document_id"]
                    row[side+"_page"] = source["page"]
                    row[side+"_text"] = source["text"]
                    row[side+"_change"] = " | ".join(x[2] for x in masked(source["text"])[1])
                candidates.append(row)
    return candidates


def freeze(sources, scores, folds):
    candidates = mine(sources, scores)
    write(DEST/"mined_candidates.csv", candidates, fields=FIELDS)
    counts = []
    for f in folds:
        party = f["held_party"]
        rows = [r for r in candidates if (r["party"] == party if party else r["year"] == "2024")]
        # Retain one instance per wording pair per transition. Keep all IDs for retrieval.
        selected = {}
        for row in rows:
            if row["reference"] != "uncertain":
                pair = row["party"], row["year"], normalize(row["earlier_text"]), normalize(row["later_text"])
                selected.setdefault(pair, row)
        write(DEST/f["fold"]/"mined.csv", selected.values(), fields=FIELDS)
        counts.append(dict(fold=f["fold"], raw_candidates=len(rows),
                           uncertain=sum(r["reference"]=="uncertain" for r in rows),
                           scored_pairs=len(selected), same=sum(r["reference"]=="same" for r in selected.values()),
                           revised=sum(r["reference"]=="revised" for r in selected.values())))
    write(DEST/"mined_counts.csv", counts)
    return candidates
