"""Training and evaluation loops for the IMDB MLP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from imdb_sentiment.data import collate_batch
from imdb_sentiment.model import SentimentMLP


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_optimizer(model: SentimentMLP, name: str, learning_rate: float) -> torch.optim.Optimizer:
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=learning_rate)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=learning_rate)
    raise ValueError(f"Unknown optimizer: {name}")


def run_epoch(
    model: SentimentMLP,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for labels, tokens, offsets in loader:
            labels = labels.to(device)
            tokens = tokens.to(device)
            offsets = offsets.to(device)
            if train:
                optimizer.zero_grad()
            logits = model(tokens, offsets)
            loss = criterion(logits, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.item()) * labels.size(0)
            total_correct += int((logits.argmax(dim=1) == labels).sum().item())
            total_count += int(labels.size(0))
    return total_loss / total_count, total_correct / total_count


def train_model(
    model: SentimentMLP,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    *,
    epochs: int,
    learning_rate: float,
    optimizer_name: str,
    device: torch.device,
) -> dict[str, list[float]]:
    model.to(device)
    optimizer = make_optimizer(model, optimizer_name, learning_rate)
    criterion = nn.CrossEntropyLoss()
    history = {"train_loss": [], "train_acc": [], "eval_loss": [], "eval_acc": []}
    for _ in range(epochs):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        eval_loss, eval_acc = run_epoch(model, eval_loader, criterion, device)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["eval_loss"].append(eval_loss)
        history["eval_acc"].append(eval_acc)
    return history


def make_loader(dataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_batch)


def save_checkpoint(path: str | Path, model: SentimentMLP, extra: dict[str, Any] | None = None) -> None:
    payload = {"state_dict": model.state_dict(), "hidden_dim": model.hidden_dim}
    if extra:
        payload.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, vocab_size: int, embed_dim: int, num_classes: int) -> SentimentMLP:
    payload = torch.load(path, map_location="cpu")
    model = SentimentMLP(vocab_size, embed_dim, num_classes, payload.get("hidden_dim"))
    model.load_state_dict(payload["state_dict"])
    return model
