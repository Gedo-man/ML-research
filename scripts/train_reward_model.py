#!/usr/bin/env python3
"""Train the DistilBERT pairwise reward model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from news_summarization.config import load_config
from news_summarization.data import load_preference_split
from news_summarization.device import resolve_device
from news_summarization.reward import (
    DistilBertRewardModel,
    PairwisePreferenceDataset,
    save_reward_model,
    train_reward_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/news_summarization.yaml")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(int(cfg["seed"]))
    device = resolve_device(str(cfg["device"]))
    limit = int(cfg["train_examples"] if args.limit is None else args.limit)

    train_rows = load_preference_split(cfg["preference_dataset"], "train", limit)
    tokenizer = AutoTokenizer.from_pretrained(cfg["custom_reward_backbone"])
    dataset = PairwisePreferenceDataset(train_rows, tokenizer, max_length=int(cfg["max_source_length"]))
    loader = DataLoader(dataset, batch_size=int(cfg["reward_batch_size"]), shuffle=True)
    model = DistilBertRewardModel(cfg["custom_reward_backbone"])
    history = train_reward_model(
        model,
        loader,
        epochs=int(cfg["reward_epochs"]),
        learning_rate=float(cfg["reward_learning_rate"]),
        device=device,
    )
    output_dir = Path(cfg["checkpoint_dir"]) / "reward_model"
    save_reward_model(model, tokenizer, output_dir, cfg["custom_reward_backbone"])
    results_dir = Path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    payload = {"train_loss": history, "n": len(train_rows)}
    (results_dir / "reward_model_train.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
