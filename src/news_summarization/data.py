"""Dataset loading and preference-pair formatting."""

from __future__ import annotations

from typing import Any


def parse_preference_example(example: dict[str, Any]) -> dict[str, str]:
    """Normalize OpenAI and HuggingFaceH4 comparison rows to prompt/chosen/rejected."""
    if "responses" in example:
        post = example["meta"]["post"]
        summaries = example["responses"]
        choice = int(example["label"])
    elif "summaries" in example:
        info = example.get("info") or example.get("meta") or {}
        post = info["post"]
        summaries = example["summaries"]
        choice = int(example["choice"] if "choice" in example else example["label"])
    else:
        raise KeyError("Preference example is missing summaries/responses")

    if choice not in (0, 1):
        raise ValueError(f"Preference choice must be 0 or 1, got {choice}")
    chosen = summaries[choice]["text"]
    rejected = summaries[1 - choice]["text"]
    return {
        "prompt": "summarize: " + post,
        "post": post,
        "chosen": chosen,
        "rejected": rejected,
    }


def format_preference_dataset(dataset):
    return dataset.map(parse_preference_example, remove_columns=dataset.column_names)


def load_cnn_dailymail(split: str, limit: int | None, dataset_name: str, config_name: str):
    from datasets import load_dataset

    data = load_dataset(dataset_name, config_name, split=split)
    data = data.filter(lambda row: bool(row["article"]) and bool(row["highlights"]))
    if limit is not None:
        data = data.select(range(min(limit, len(data))))
    return data


def load_preference_split(dataset_name: str, split: str, limit: int | None):
    from datasets import load_dataset

    data = load_dataset(dataset_name, split=split)
    if limit is not None:
        data = data.select(range(min(limit, len(data))))
    return format_preference_dataset(data)
