"""Pairwise DistilBERT reward model and Hugging Face reward scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer


class PairwisePreferenceDataset(Dataset):
    def __init__(self, rows: Sequence[dict[str, str]], tokenizer, max_length: int = 512):
        self.rows = list(rows)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def _encode(self, post: str, summary: str) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            post + " TL;DR: " + summary,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {key: value.squeeze(0) for key, value in encoded.items()}

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        chosen = self._encode(row["post"], row["chosen"])
        rejected = self._encode(row["post"], row["rejected"])
        return {
            "chosen_input_ids": chosen["input_ids"],
            "chosen_attention_mask": chosen["attention_mask"],
            "rejected_input_ids": rejected["input_ids"],
            "rejected_attention_mask": rejected["attention_mask"],
        }


class DistilBertRewardModel(nn.Module):
    def __init__(self, backbone_name: str = "distilbert-base-uncased"):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone_name)
        hidden = self.encoder.config.hidden_size
        self.head = nn.Linear(hidden, 1)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls = hidden[:, 0, :]
        return self.head(cls).squeeze(-1)


def pairwise_accuracy(chosen_scores: torch.Tensor, rejected_scores: torch.Tensor) -> float:
    return float((chosen_scores > rejected_scores).float().mean().item())


def train_reward_model(
    model: DistilBertRewardModel,
    loader: DataLoader,
    *,
    epochs: int,
    learning_rate: float,
    device: torch.device,
) -> list[float]:
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    loss_fn = nn.MarginRankingLoss(margin=0.5)
    history: list[float] = []
    target = None
    for _ in range(epochs):
        model.train()
        total = 0.0
        steps = 0
        for batch in loader:
            optimizer.zero_grad()
            chosen = model(
                batch["chosen_input_ids"].to(device),
                batch["chosen_attention_mask"].to(device),
            )
            rejected = model(
                batch["rejected_input_ids"].to(device),
                batch["rejected_attention_mask"].to(device),
            )
            if target is None or target.size(0) != chosen.size(0):
                target = torch.ones_like(chosen)
            loss = loss_fn(chosen, rejected, target)
            loss.backward()
            optimizer.step()
            total += float(loss.item())
            steps += 1
        scheduler.step()
        history.append(total / max(steps, 1))
    return history


def save_reward_model(
    model: DistilBertRewardModel,
    tokenizer,
    output_dir: str | Path,
    backbone_name: str,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "reward_model.pt")
    tokenizer.save_pretrained(output_dir)
    (output_dir / "backbone.txt").write_text(backbone_name, encoding="utf-8")


def load_reward_model(output_dir: str | Path, device: torch.device) -> tuple[DistilBertRewardModel, AutoTokenizer]:
    output_dir = Path(output_dir)
    backbone = (output_dir / "backbone.txt").read_text(encoding="utf-8").strip()
    tokenizer = AutoTokenizer.from_pretrained(output_dir)
    model = DistilBertRewardModel(backbone)
    model.load_state_dict(torch.load(output_dir / "reward_model.pt", map_location="cpu"))
    model.to(device)
    model.eval()
    return model, tokenizer


class HuggingFaceRewardScorer:
    def __init__(self, model_name: str, device: torch.device):
        from transformers import AutoModelForSequenceClassification

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        self.model.eval()

    @torch.no_grad()
    def score(self, text: str) -> float:
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        ).to(self.device)
        logits = self.model(**encoded).logits
        return float(logits[0][0].item())


class CustomRewardScorer:
    def __init__(self, model: DistilBertRewardModel, tokenizer, device: torch.device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.eval()

    @torch.no_grad()
    def score_pair_text(self, post: str, summary: str) -> float:
        encoded = self.tokenizer(
            post + " TL;DR: " + summary,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        ).to(self.device)
        return float(self.model(encoded["input_ids"], encoded["attention_mask"])[0].item())
