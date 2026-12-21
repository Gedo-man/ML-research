#!/usr/bin/env python3
"""Train and evaluate the IMDB MLP sentiment configs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from imdb_sentiment.config import load_config
from imdb_sentiment.data import ReviewDataset, build_vocab, load_imdb_splits
from imdb_sentiment.evaluate import collect_mistakes
from imdb_sentiment.model import SentimentMLP
from imdb_sentiment.train import (
    load_checkpoint,
    make_loader,
    resolve_device,
    save_checkpoint,
    train_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/imdb_sentiment.yaml")
    parser.add_argument("--eval-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    torch.manual_seed(int(cfg["seed"]))
    device = resolve_device(str(cfg["device"]))

    train_texts, train_labels, test_texts, test_labels = load_imdb_splits(cfg["dataset_name"])
    vocab = build_vocab(train_texts, min_freq=int(cfg["min_freq"]), max_vocab=cfg["max_vocab"])
    train_ds = ReviewDataset(train_texts, train_labels, vocab)
    test_ds = ReviewDataset(test_texts, test_labels, vocab)
    train_loader = make_loader(train_ds, int(cfg["batch_size"]), shuffle=True)
    test_loader = make_loader(test_ds, int(cfg["batch_size"]), shuffle=False)

    checkpoint_dir = Path(cfg["checkpoint_dir"])
    results_dir = Path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, object] = {"vocab_size": len(vocab), "configs": {}}
    plt.figure(figsize=(10, 5))

    for name, hidden_dim in cfg["configs"].items():
        ckpt = checkpoint_dir / f"{name}.pt"
        if args.eval_only:
            model = load_checkpoint(ckpt, len(vocab), int(cfg["embed_dim"]), int(cfg["num_classes"]))
            history = {"eval_acc": []}
        else:
            model = SentimentMLP(
                len(vocab),
                int(cfg["embed_dim"]),
                int(cfg["num_classes"]),
                hidden_dim,
            )
            history = train_model(
                model,
                train_loader,
                test_loader,
                epochs=int(cfg["epochs"]),
                learning_rate=float(cfg["learning_rate"]),
                optimizer_name=str(cfg["optimizer"]),
                device=device,
            )
            save_checkpoint(
                ckpt,
                model,
                extra={"vocab_size": len(vocab), "embed_dim": int(cfg["embed_dim"])},
            )
            plt.plot(range(1, len(history["eval_acc"]) + 1), history["eval_acc"], marker="o", label=name)

        model.to(device)
        mistakes = collect_mistakes(model, test_loader, vocab, device)
        summary["configs"][name] = {
            "hidden_dim": hidden_dim,
            "history": history,
            "mistakes": mistakes,
        }

    if not args.eval_only:
        plt.xlabel("Epoch")
        plt.ylabel("Test accuracy")
        plt.title("IMDB MLP test accuracy")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(results_dir / "test_accuracy.png")
        plt.close()

    (results_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v["mistakes"]["wrong"] for k, v in summary["configs"].items()}, indent=2))


if __name__ == "__main__":
    main()
