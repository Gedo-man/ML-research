#!/usr/bin/env python3
"""Train T5 with encoder-decoder DPO on preference pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from news_summarization.config import load_config
from news_summarization.data import load_preference_split
from news_summarization.device import resolve_device
from news_summarization.dpo import save_policy, train_dpo
from news_summarization.seq2seq import load_seq2seq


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

    rows = list(load_preference_split(cfg["preference_dataset"], "train", limit))
    policy, tokenizer = load_seq2seq(cfg["policy_model"], device)
    reference, _ = load_seq2seq(cfg["policy_model"], device)
    history = train_dpo(
        policy,
        reference,
        tokenizer,
        rows,
        epochs=int(cfg["dpo_epochs"]),
        batch_size=int(cfg["dpo_batch_size"]),
        learning_rate=float(cfg["dpo_learning_rate"]),
        beta=float(cfg["dpo_beta"]),
        device=device,
        max_source_length=int(cfg["max_source_length"]),
        max_target_length=int(cfg["max_summary_tokens"]),
    )
    output_dir = Path(cfg["checkpoint_dir"]) / "dpo_t5"
    save_policy(policy, tokenizer, output_dir)
    results_dir = Path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    payload = {"train_loss": history, "n": len(rows)}
    (results_dir / "dpo_train.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
