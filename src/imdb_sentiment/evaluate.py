"""Error analysis on trained IMDB models."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from imdb_sentiment.data import decode_ids
from imdb_sentiment.model import SentimentMLP


def collect_mistakes(
    model: SentimentMLP,
    loader: DataLoader,
    vocab: dict[str, int],
    device: torch.device,
    limit: int = 5,
) -> dict[str, Any]:
    model.eval()
    mistakes: list[dict[str, Any]] = []
    total = 0
    wrong = 0
    with torch.no_grad():
        for labels, tokens, offsets in loader:
            labels_device = labels.to(device)
            tokens_device = tokens.to(device)
            offsets_device = offsets.to(device)
            preds = model(tokens_device, offsets_device).argmax(dim=1).cpu()
            for i, (pred, label) in enumerate(zip(preds.tolist(), labels.tolist())):
                total += 1
                if pred == label:
                    continue
                wrong += 1
                if len(mistakes) >= limit:
                    continue
                start = int(offsets[i].item())
                end = int(offsets[i + 1].item()) if i + 1 < len(offsets) else int(tokens.numel())
                mistakes.append(
                    {
                        "true_label": label,
                        "predicted": pred,
                        "text": decode_ids(tokens[start:end].tolist(), vocab)[:300],
                    }
                )
    return {"total": total, "wrong": wrong, "examples": mistakes}
