"""Summarization metrics. Reward scaling is explicit."""

from __future__ import annotations

from typing import Sequence


def compute_rouge_meteor(predictions: Sequence[str], references: Sequence[str]) -> dict[str, float]:
    import evaluate

    rouge = evaluate.load("rouge")
    meteor = evaluate.load("meteor")
    rouge_scores = rouge.compute(predictions=list(predictions), references=list(references))
    meteor_score = meteor.compute(predictions=list(predictions), references=list(references))
    result = {key: float(value) for key, value in rouge_scores.items()}
    result["meteor"] = float(meteor_score["meteor"])
    return result


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("Cannot average an empty sequence")
    return float(sum(values) / len(values))
