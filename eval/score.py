"""Score raw Video-QA predictions without loading a model."""

import argparse
import json
import re
import unicodedata
from fractions import Fraction
from pathlib import Path


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().strip().rstrip(".。").strip()
    return re.sub(r"[\s‐‑–—-]+", " ", text)


def score_one(item, prediction):
    if not isinstance(prediction, str):
        return Fraction(0)
    if item["task"] != "T1":
        return Fraction(normalize(prediction) == normalize(item["answer"]))

    text = unicodedata.normalize("NFKC", prediction).strip()
    if len(text) > 256 or not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", text):
        return Fraction(0)

    # Use exact decimals so errors on a threshold count as correct.
    truth = Fraction(str(item["metadata"]["value"]))
    if truth <= 0:
        raise ValueError(f"{item['id']}: MRA requires a positive metadata.value.")
    error = abs(Fraction(text) - truth)
    hits = sum(100 * error <= percent * truth for percent in range(5, 51, 5))
    return Fraction(hits, 10)


def score(items, predictions):
    ids = {item["id"] for item in items}
    if len(ids) != len(items):
        raise ValueError("Duplicate ID in qa_pairs.json.")

    answers = {}
    for row in predictions:
        key = row["id"]
        if key not in ids:
            raise ValueError(f"Unknown prediction ID: {key}")
        if key in answers:
            raise ValueError(f"Duplicate prediction ID: {key}")
        answers[key] = row.get("prediction")

    metrics = {}
    for task in ("T1", "T2", "T3", "T4"):
        values = [
            score_one(item, answers.get(item["id"]))
            for item in items
            if item["task"] == task
        ]
        if not values:
            raise ValueError(f"No questions for {task}.")
        metric = "MRA" if task == "T1" else "ACC"
        metrics[f"{task}_{metric}"] = float(sum(values) / len(values))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qa", type=Path, help="Path to qa_pairs.json")
    parser.add_argument("predictions", type=Path, help="JSONL with id and prediction")
    args = parser.parse_args()
    items = json.loads(args.qa.read_text(encoding="utf-8"), parse_float=str)
    with args.predictions.open(encoding="utf-8") as file:
        predictions = (json.loads(line) for line in file if line.strip())
        print(json.dumps(score(items, predictions), indent=2))


if __name__ == "__main__":
    main()
