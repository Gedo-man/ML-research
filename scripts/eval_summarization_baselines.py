#!/usr/bin/env python3
"""Evaluate pretrained T5 summarizers on CNN/DailyMail."""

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
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(int(cfg["seed"]))
    device = resolve_device(str(cfg["device"]))
    limit = int(cfg["eval_examples"] if args.limit is None else args.limit)
    models = args.models or list(cfg["baseline_models"])

    rows = load_cnn_dailymail(
        "test",
        limit,
        cfg["summarization_dataset"],
        cfg["summarization_config"],
    )
    articles = list(rows["article"])
    references = list(rows["highlights"])
    scorer = HuggingFaceRewardScorer(cfg["reward_model_name"], device)

    results_dir = Path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    for model_name in models:
        model, tokenizer = load_seq2seq(model_name, device)
        predictions = generate_summaries(
            model,
            tokenizer,
            articles,
            device,
            max_source_length=int(cfg["max_source_length"]),
            max_summary_tokens=int(cfg["max_summary_tokens"]),
        )
        metrics = compute_rouge_meteor(predictions, references)
        metrics["reward_logit_mean"] = mean([scorer.score(text) for text in predictions])
        metrics["n"] = len(predictions)
        report[model_name] = metrics
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out = results_dir / "baseline_metrics.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
