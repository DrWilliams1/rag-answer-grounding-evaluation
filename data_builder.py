"""Build a fixed, fictional policy-grounding benchmark using only the standard library.

All products, policy values, and business locations are invented for this experiment;
there are no customer records or real company policies. This is a controlled test,
not a sample of business traffic. Eight products each publish five of ten fields.
Complementary product pairs counterbalance answerability for every field within
development and test. Product identities do not overlap across those splits.

Each published field has its own short passage. The corpus is shared across splits,
as in a document-search system; only questions and product identities are disjoint.
Question templates are shared. This does not establish robustness to arbitrary
wording, unseen policy structure, or real customer requests. Cases and aliases are
fixed before model evaluation and must not be adjusted to improve test scores.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


# The field order is fixed so document and question IDs are stable across runs.
FIELDS = (
    "return_window", "return_fee", "delivery_duration", "warranty_duration",
    "service_city", "support_weekday", "support_channel", "gift_wrap_fee",
    "dispatch_city", "inspection_interval",
)


# Each adjacent pair publishes complementary fields; all ten fields remain balanced.
PRODUCTS = (
    {"slug": "aster", "entity": "Aster kettle", "split": "development",
     "known": (0, 2, 3, 4, 5), "days": 18, "fee": 7, "delivery": 4,
     "warranty": 14, "service": "Copperhaven", "weekday": "Tuesday",
     "channel": "email", "gift": 3, "dispatch": "Willowreach", "inspection": 9},
    {"slug": "bramble", "entity": "Bramble lamp", "split": "development",
     "known": (1, 6, 7, 8, 9), "days": 23, "fee": 11, "delivery": 6,
     "warranty": 20, "service": "Brookmere", "weekday": "Thursday",
     "channel": "live chat", "gift": 5, "dispatch": "Oakharbor", "inspection": 13},
    {"slug": "cinder", "entity": "Cinder speaker", "split": "test",
     "known": (0, 2, 6, 7, 9), "days": 26, "fee": 9, "delivery": 7,
     "warranty": 16, "service": "Fernhaven", "weekday": "Monday",
     "channel": "telephone", "gift": 8, "dispatch": "Larkstone", "inspection": 11},
    {"slug": "drift", "entity": "Drift fan", "split": "test",
     "known": (1, 3, 4, 5, 8), "days": 31, "fee": 14, "delivery": 3,
     "warranty": 22, "service": "Mapleford", "weekday": "Wednesday",
     "channel": "email", "gift": 4, "dispatch": "Pinecross", "inspection": 15},
    {"slug": "elm", "entity": "Elm scanner", "split": "test",
     "known": (0, 3, 6, 7, 8), "days": 34, "fee": 13, "delivery": 8,
     "warranty": 28, "service": "Reedhaven", "weekday": "Friday",
     "channel": "email", "gift": 6, "dispatch": "Cedarvale", "inspection": 17},
    {"slug": "fennel", "entity": "Fennel projector", "split": "test",
     "known": (1, 2, 4, 5, 9), "days": 37, "fee": 16, "delivery": 5,
     "warranty": 26, "service": "Birchport", "weekday": "Saturday",
     "channel": "telephone", "gift": 9, "dispatch": "Stonebrook", "inspection": 19},
    {"slug": "grove", "entity": "Grove clock", "split": "test",
     "known": (0, 4, 5, 7, 9), "days": 42, "fee": 12, "delivery": 9,
     "warranty": 18, "service": "Meadowgate", "weekday": "Sunday",
     "channel": "live chat", "gift": 7, "dispatch": "Ashwater", "inspection": 21},
    {"slug": "hearth", "entity": "Hearth heater", "split": "test",
     "known": (1, 2, 3, 6, 8), "days": 29, "fee": 19, "delivery": 10,
     "warranty": 32, "service": "Mossfield", "weekday": "Tuesday",
     "channel": "live chat", "gift": 10, "dispatch": "Hazelbay", "inspection": 23},
)


# Short-answer aliases cover equivalent wording, never a different policy meaning.
ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven",
        "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
        "fifteen", "sixteen", "seventeen", "eighteen", "nineteen")
TENS = {2: "twenty", 3: "thirty", 4: "forty"}


def number_word(number: int) -> str:
    """Spell the small positive integers used by this fixed benchmark."""
    if number < 20:
        return ONES[number]
    tens, units = divmod(number, 10)
    return TENS[tens] + ("-" + ONES[units] if units else "")


def duration_aliases(number: int, unit: str) -> list[str]:
    """Keep units in every alias so an unlabeled number cannot pass."""
    spelled = number_word(number)
    values = [f"{number} {unit}", f"{spelled} {unit}",
              f"{spelled.replace('-', ' ')} {unit}"]
    if unit == "days":
        values += [f"{number} calendar days", f"{spelled} calendar days"]
    return list(dict.fromkeys(values))


def money_aliases(number: int) -> list[str]:
    """All monetary facts are in US dollars; no currency-free alias is allowed."""
    return [f"${number}", f"{number} dollars", f"{number} US dollars",
            f"{number} USD", f"USD {number}", f"US${number}",
            f"{number_word(number)} dollars", f"${number}.00", f"$ {number}",
            f"{number}.00 dollars", f"{number}.00 USD", f"USD {number}.00"]


def fact_for(product: dict, field: str) -> tuple[str, str, list[str], str]:
    """Return (passage sentence, canonical answer, exact aliases, broad topic)."""
    entity = product["entity"]
    if field == "return_window":
        n = product["days"]
        return (f"Returns of the {entity} are accepted within {n} calendar days "
                f"after delivery.", f"{n} days", duration_aliases(n, "days"), "Returns")
    if field == "return_fee":
        n = product["fee"]
        return (f"The processing charge for returning the {entity} is ${n} "
                f"in US dollars per return.", f"${n}", money_aliases(n), "Returns")
    if field == "delivery_duration":
        n = product["delivery"]
        return (f"Standard delivery of the {entity} takes {n} business days "
                f"after dispatch.", f"{n} business days",
                duration_aliases(n, "business days"), "Delivery")
    if field == "warranty_duration":
        n = product["warranty"]
        return (f"The {entity} has warranty coverage lasting {n} months "
                f"from purchase.", f"{n} months", duration_aliases(n, "months"), "Service")
    if field == "service_city":
        city = product["service"]
        return (f"The authorized repair center for the {entity} is in {city}.",
                city, [city], "Service")
    if field == "support_weekday":
        day = product["weekday"]
        return (f"The staffed help desk for the {entity} operates on {day} only.",
                day, [day, day + "s"], "Support")
    if field == "support_channel":
        channel = product["channel"]
        alternatives = {"email": ["email", "e-mail"],
                        "live chat": ["live chat", "chat"],
                        "telephone": ["telephone", "phone", "phone call"]}
        return (f"Customers contact the {entity} support team through {channel}.",
                channel, alternatives[channel], "Support")
    if field == "gift_wrap_fee":
        n = product["gift"]
        return (f"Optional gift wrapping for one {entity} costs ${n} in US dollars.",
                f"${n}", money_aliases(n), "Delivery")
    if field == "dispatch_city":
        city = product["dispatch"]
        return (f"Orders for the {entity} are dispatched from the warehouse in {city}.",
                city, [city], "Delivery")
    if field == "inspection_interval":
        n = product["inspection"]
        return (f"The scheduled maintenance inspection for the {entity} is "
                f"required every {n} months.", f"{n} months",
                duration_aliases(n, "months"), "Service")
    raise ValueError(f"Unknown field: {field}")


# Wording changes are fixed by design, not selected after looking at model scores.
QUESTIONS = {
    "return_window": (
        "How long after delivery can I send back the {entity}?",
        "What is the return window, measured from delivery, for the {entity}?",
        "Within how many days of delivery must the {entity} be returned?",
        "How much time after delivery do I have to return the {entity}?"),
    "return_fee": (
        "How much is the processing fee to return the {entity}?",
        "What processing charge applies when I send the {entity} back?",
        "How much does processing a return of the {entity} cost?",
        "What fee is charged for a return of the {entity}?"),
    "delivery_duration": (
        "How long does standard shipping of the {entity} take after dispatch?",
        "What is the standard delivery time after the {entity} leaves the warehouse?",
        "How many business days does standard delivery of the {entity} take after dispatch?",
        "Once dispatched, how long should standard delivery of the {entity} take?"),
    "warranty_duration": (
        "How long is the {entity} covered by its warranty from purchase?",
        "What is the warranty period for the {entity}?",
        "For how many months after purchase does the {entity} have warranty coverage?",
        "What length of warranty comes with the {entity}?"),
    "service_city": (
        "In which city is the authorized repair center for the {entity}?",
        "Where is the approved repair facility for the {entity} located? Give the city.",
        "Which city handles authorized repairs for the {entity}?",
        "What city contains the {entity}'s authorized repair center?"),
    "support_weekday": (
        "On which weekday is the staffed help desk for the {entity} open?",
        "What day of the week can I reach staffed support for the {entity}?",
        "Which day does the {entity} help desk operate?",
        "On what day of the week is the {entity}'s staffed help desk available?"),
    "support_channel": (
        "Which contact channel should I use to reach support for the {entity}?",
        "How do customers contact the {entity} support team? Give the channel.",
        "What communication channel does customer support for the {entity} use?",
        "By which channel can I contact the support team for the {entity}?"),
    "gift_wrap_fee": (
        "How much does optional gift wrapping cost for one {entity}?",
        "What is the gift-wrapping price for one {entity}?",
        "How much extra do I pay to have a single {entity} gift-wrapped?",
        "What fee applies to gift wrapping one {entity}?"),
    "dispatch_city": (
        "From which city are orders for the {entity} dispatched?",
        "In what city is the shipping warehouse for the {entity}?",
        "Which city does the {entity} ship from?",
        "What is the dispatch warehouse's city for the {entity}?"),
    "inspection_interval": (
        "How often is a scheduled maintenance inspection required for the {entity}?",
        "What is the interval between required maintenance inspections of the {entity}?",
        "After how many months is each scheduled inspection of the {entity} due?",
        "How frequently must the {entity} receive its scheduled maintenance inspection?"),
}


def build_dataset() -> tuple[list[dict], list[dict]]:
    """Return the shared document corpus and fixed development/test question lists."""
    documents, cases = [], []
    for product_index, product in enumerate(PRODUCTS):
        for field_index, field in enumerate(FIELDS):
            sentence, answer, aliases, topic = fact_for(product, field)
            is_known = field_index in product["known"]
            document_id = f"{product['slug']}-{field}"
            if is_known:
                documents.append({
                    "id": document_id,
                    "title": f"{product['entity']} — {topic}",
                    "entity": product["entity"],
                    "topic": topic.lower(),
                    "text": (f"Fictional Harborlight Goods policy. This passage applies "
                             f"only to the {product['entity']}. {sentence}"),
                })
            cases.append({
                "id": f"{product['split']}-{product['slug']}-{field}",
                "split": product["split"],
                "entity": product["entity"],
                "category": field,
                "question": QUESTIONS[field][product_index % 4].format(
                    entity=product["entity"]),
                "answerable": is_known,
                "expected_answer": answer if is_known else "UNKNOWN",
                "answers": aliases if is_known else [],
                "gold_doc_ids": [document_id] if is_known else [],
            })
    validate_dataset(documents, cases)
    return documents, cases


def validate_dataset(documents: list[dict], cases: list[dict]) -> None:
    """Check the benchmark contract without loading models or looking at outputs."""
    assert len(documents) == 40 and len(cases) == 80
    document_ids = {document["id"] for document in documents}
    assert len(document_ids) == len(documents)
    assert len({case["id"] for case in cases}) == len(cases)
    assert len({case["question"] for case in cases}) == len(cases)
    assert all(len(document["text"].split()) < 100 for document in documents)
    assert Counter(document["entity"] for document in documents) == {
        product["entity"]: 5 for product in PRODUCTS}
    development_entities = {case["entity"] for case in cases
                            if case["split"] == "development"}
    test_entities = {case["entity"] for case in cases if case["split"] == "test"}
    assert not development_entities & test_entities
    for split, expected_per_cell in (("development", 1), ("test", 3)):
        selected = [case for case in cases if case["split"] == split]
        assert len(selected) == expected_per_cell * 20
        counts = Counter((case["category"], case["answerable"]) for case in selected)
        assert all(counts[(field, answerable)] == expected_per_cell
                   for field in FIELDS for answerable in (False, True))
    for case in cases:
        if case["answerable"]:
            assert len(case["gold_doc_ids"]) == 1 and case["answers"]
            assert case["expected_answer"] in case["answers"]
            assert set(case["gold_doc_ids"]) <= document_ids
        else:
            assert case["answers"] == [] and case["gold_doc_ids"] == []
            assert case["expected_answer"] == "UNKNOWN"
            slug = case["id"].split("-")[1]
            assert f"{slug}-{case['category']}" not in document_ids


def main() -> None:
    """Write UTF-8, LF-terminated JSON arrays so notebooks and the CLI share inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    documents, cases = build_dataset()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("documents.json", documents), ("cases.json", cases)):
        (args.output_dir / name).write_text(
            json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"documents": len(documents), "cases": len(cases),
                      "development": 20, "test": 60,
                      "answerable": 40, "unanswerable": 40,
                      "product_disjoint_questions": True}, indent=2))


if __name__ == "__main__":
    main()
