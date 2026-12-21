"""Encoder-decoder DPO loss and training loop for T5."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from news_summarization.seq2seq import sequence_logprobs


def dpo_loss(
    policy_chosen: torch.Tensor,
    policy_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    advantage = (policy_chosen - ref_chosen) - (policy_rejected - ref_rejected)
    return -torch.nn.functional.logsigmoid(beta * advantage).mean()


def train_dpo(
    policy,
    reference,
    tokenizer,
    rows: list[dict[str, str]],
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    beta: float,
    device: torch.device,
    max_source_length: int,
    max_target_length: int,
) -> list[float]:
    policy.to(device)
    reference.to(device)
    reference.eval()
    for param in reference.parameters():
        param.requires_grad_(False)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=learning_rate)
    history: list[float] = []

    def collate(batch):
        return {
            "prompt": [row["prompt"] for row in batch],
            "chosen": [row["chosen"] for row in batch],
            "rejected": [row["rejected"] for row in batch],
        }

    loader = DataLoader(rows, batch_size=batch_size, shuffle=True, collate_fn=collate)
    for _ in range(epochs):
        policy.train()
        total = 0.0
        steps = 0
        for batch in loader:
            optimizer.zero_grad()
            policy_chosen = sequence_logprobs(
                policy, tokenizer, batch["prompt"], batch["chosen"], device, max_source_length, max_target_length
            )
            policy_rejected = sequence_logprobs(
                policy, tokenizer, batch["prompt"], batch["rejected"], device, max_source_length, max_target_length
            )
            with torch.no_grad():
                ref_chosen = sequence_logprobs(
                    reference, tokenizer, batch["prompt"], batch["chosen"], device, max_source_length, max_target_length
                )
                ref_rejected = sequence_logprobs(
                    reference, tokenizer, batch["prompt"], batch["rejected"], device, max_source_length, max_target_length
                )
            loss = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta)
            loss.backward()
            optimizer.step()
            total += float(loss.item())
            steps += 1
        history.append(total / max(steps, 1))
    return history


def save_policy(model, tokenizer, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
