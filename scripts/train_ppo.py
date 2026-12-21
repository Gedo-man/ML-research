#!/usr/bin/env python3
"""Train T5 with a compact PPO loop and a reward model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from news_summarization.config import load_config
from news_summarization.data import load_cnn_dailymail
from news_summarization.device import resolve_device
from news_summarization.dpo import save_policy
from news_summarization.ppo import train_ppo
from news_summarization.reward import HuggingFaceRewardScorer, load_reward_model
from news_summarization.seq2seq import load_seq2seq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/news_summarization.yaml")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--reward-source",
        choices=("huggingface", "custom"),
        default="huggingface",
        help="huggingface uses the public DeBERTa reward model; custom loads the trained DistilBERT checkpoint.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(int(cfg["seed"]))
    device = resolve_device(str(cfg["device"]))
    limit = int(cfg["train_examples"] if args.limit is None else args.limit)

    rows = load_cnn_dailymail(
        "train",
        limit,
        cfg["summarization_dataset"],
        cfg["summarization_config"],
    )
    posts = list(rows["article"])
    policy, tokenizer = load_seq2seq(cfg["policy_model"], device)
    reference, _ = load_seq2seq(cfg["policy_model"], device)

    if args.reward_source == "custom":
        reward_model, reward_tokenizer = load_reward_model(Path(cfg["checkpoint_dir"]) / "reward_model", device)

        def reward_fn(post: str, summary: str) -> float:
            encoded = reward_tokenizer(
                post + " TL;DR: " + summary,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=512,
            ).to(device)
            with torch.no_grad():
                return float(reward_model(encoded["input_ids"], encoded["attention_mask"])[0].item())
    else:
        scorer = HuggingFaceRewardScorer(cfg["reward_model_name"], device)

        def reward_fn(post: str, summary: str) -> float:
            return scorer.score(summary)

    history = train_ppo(
        policy,
        reference,
        tokenizer,
        reward_fn,
        posts,
        steps=int(cfg["ppo_steps"]),
        batch_size=int(cfg["ppo_batch_size"]),
        learning_rate=float(cfg["ppo_learning_rate"]),
        clip=float(cfg["ppo_clip"]),
        kl_coef=float(cfg["ppo_kl_coef"]),
        device=device,
        max_source_length=int(cfg["max_source_length"]),
        max_summary_tokens=int(cfg["max_summary_tokens"]),
    )
    output_dir = Path(cfg["checkpoint_dir"]) / "ppo_t5"
    save_policy(policy, tokenizer, output_dir)
    results_dir = Path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    payload = {"train_loss": history, "n": len(posts), "reward_source": args.reward_source}
    (results_dir / "ppo_train.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"steps": len(history), "last_loss": history[-1]}, indent=2))


if __name__ == "__main__":
    main()
