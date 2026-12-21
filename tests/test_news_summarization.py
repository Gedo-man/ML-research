from __future__ import annotations

import torch

from news_summarization.data import parse_preference_example
from news_summarization.dpo import dpo_loss
from news_summarization.metrics import mean
from news_summarization.ppo import ppo_clip_loss
from news_summarization.reward import PairwisePreferenceDataset, pairwise_accuracy


class DummyTokenizer:
    def __call__(self, text, truncation, padding, max_length, return_tensors):
        ids = torch.arange(max_length).unsqueeze(0) % 7
        mask = torch.ones(1, max_length, dtype=torch.long)
        return {"input_ids": ids, "attention_mask": mask}


def test_parse_openai_and_h4_preference_rows():
    openai_row = {
        "info": {"post": "A long post"},
        "summaries": [{"text": "first"}, {"text": "second"}],
        "choice": 1,
    }
    h4_row = {
        "meta": {"post": "A long post"},
        "responses": [{"text": "first"}, {"text": "second"}],
        "label": 1,
    }
    parsed_openai = parse_preference_example(openai_row)
    parsed_h4 = parse_preference_example(h4_row)
    assert parsed_openai == parsed_h4
    assert parsed_h4["prompt"] == "summarize: A long post"
    assert parsed_h4["chosen"] == "second"
    assert parsed_h4["rejected"] == "first"


def test_pairwise_dataset_shapes():
    rows = [{"post": "post", "chosen": "good", "rejected": "bad"}]
    dataset = PairwisePreferenceDataset(rows, DummyTokenizer(), max_length=8)
    item = dataset[0]
    assert item["chosen_input_ids"].shape == (8,)
    assert item["rejected_attention_mask"].shape == (8,)


def test_dpo_loss_prefers_better_margin():
    better = dpo_loss(
        policy_chosen=torch.tensor([2.0]),
        policy_rejected=torch.tensor([0.0]),
        ref_chosen=torch.tensor([1.0]),
        ref_rejected=torch.tensor([1.0]),
        beta=0.1,
    )
    worse = dpo_loss(
        policy_chosen=torch.tensor([0.0]),
        policy_rejected=torch.tensor([2.0]),
        ref_chosen=torch.tensor([1.0]),
        ref_rejected=torch.tensor([1.0]),
        beta=0.1,
    )
    assert better.item() < worse.item()


def test_ppo_clip_loss_and_pairwise_accuracy():
    loss = ppo_clip_loss(
        new_logp=torch.tensor([0.0, 0.2]),
        old_logp=torch.tensor([0.0, 0.0]),
        advantage=torch.tensor([1.0, -1.0]),
        clip=0.2,
    )
    assert torch.isfinite(loss)
    acc = pairwise_accuracy(torch.tensor([1.0, 0.2]), torch.tensor([0.0, 0.3]))
    assert acc == 0.5
    assert mean([1.0, 3.0]) == 2.0
