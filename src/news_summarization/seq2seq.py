"""Shared T5 generation and sequence log-probability helpers."""

from __future__ import annotations

from typing import Sequence

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def load_seq2seq(model_name: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    return model, tokenizer


def generate_summaries(
    model,
    tokenizer,
    articles: Sequence[str],
    device: torch.device,
    *,
    max_source_length: int,
    max_summary_tokens: int,
    num_beams: int = 4,
) -> list[str]:
    model.eval()
    outputs: list[str] = []
    for article in articles:
        encoded = tokenizer(
            "summarize: " + article,
            return_tensors="pt",
            truncation=True,
            max_length=max_source_length,
        ).to(device)
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_summary_tokens,
                num_beams=num_beams,
                early_stopping=True,
            )
        outputs.append(tokenizer.decode(generated[0], skip_special_tokens=True))
    return outputs


def sequence_logprobs(
    model,
    tokenizer,
    prompts: Sequence[str],
    targets: Sequence[str],
    device: torch.device,
    max_source_length: int,
    max_target_length: int,
) -> torch.Tensor:
    encoded = tokenizer(
        list(prompts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_source_length,
    ).to(device)
    labels = tokenizer(
        list(targets),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_target_length,
    ).input_ids.to(device)
    label_mask = labels != tokenizer.pad_token_id
    labels_for_loss = labels.masked_fill(~label_mask, -100)
    outputs = model(
        input_ids=encoded["input_ids"],
        attention_mask=encoded["attention_mask"],
        labels=labels_for_loss,
    )
    log_probs = torch.log_softmax(outputs.logits, dim=-1)
    gather_index = labels.clamp(min=0).unsqueeze(-1)
    token_logp = log_probs.gather(-1, gather_index).squeeze(-1)
    return (token_logp * label_mask).sum(dim=-1)
