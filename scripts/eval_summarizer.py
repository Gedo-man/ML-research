#!/usr/bin/env python3
"""Evaluate a saved summarization checkpoint on CNN/DailyMail."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from news_summarization.config import load_config
from news_summarization.data import load_cnn_dailymail
from news_summarization.device import resolve_device
from news_summarization.metrics import compute_rouge_meteor, mean
from news_summarization.reward import HuggingFaceRewardScorer
from news_summarization.seq2seq import generate_summaries, load_seq2seq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/news_summarization.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(int(cfg["seed"]))
    device = resolve_device(str(cfg["device"]))
    limit = int(cfg["eval_examples"] if args.limit is None else args.limit)
    rows = load_cnn_dailymail(
        "test",
        limit,
        cfg["summarization_dataset"],
        cfg["summarization_config"],
    )
    model, tokenizer = load_seq2seq(args.checkpoint, device)
    predictions = generate_summaries(
        model,
        tokenizer,
        list(rows["article"]),
        device,
        max_source_length=int(cfg["max_source_length"]),
        max_summary_tokens=int(cfg["max_summary_tokens"]),
    )
    metrics = compute_rouge_meteor(predictions, list(rows["highlights"]))
    scorer = HuggingFaceRewardScorer(cfg["reward_model_name"], device)
    metrics["reward_logit_mean"] = mean([scorer.score(text) for text in predictions])
    metrics["n"] = len(predictions)
    metrics["checkpoint"] = args.checkpoint
    results_dir = Path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / "policy_metrics.json"
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
