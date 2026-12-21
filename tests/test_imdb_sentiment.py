from __future__ import annotations

import torch

from imdb_sentiment.data import (
    ReviewDataset,
    build_vocab,
    collate_batch,
    decode_ids,
    encode_text,
    tokenize,
)
from imdb_sentiment.evaluate import collect_mistakes
from imdb_sentiment.model import SentimentMLP
from imdb_sentiment.train import make_loader, resolve_device, run_epoch, train_model


TEXTS = [
    "great movie loved it",
    "awful waste of time",
    "great acting loved acting",
    "awful boring waste",
]
LABELS = [1, 0, 1, 0]


def test_tokenize_and_vocab_roundtrip():
    vocab = build_vocab(TEXTS)
    assert tokenize("great movie") == ["great", "movie"]
    ids = encode_text("great unknown-token", vocab)
    assert ids[0] == vocab["great"]
    assert ids[1] == 0
    decoded = decode_ids(ids, vocab)
    assert decoded.startswith("great ")
    assert "<unk>" in decoded


def test_collate_offsets_and_forward():
    vocab = build_vocab(TEXTS)
    dataset = ReviewDataset(TEXTS, LABELS, vocab)
    labels, tokens, offsets = collate_batch([dataset[0], dataset[1]])
    assert labels.tolist() == [1, 0]
    assert offsets.tolist()[0] == 0
    assert int(offsets[1]) == dataset[0][1].numel()
    model = SentimentMLP(len(vocab), embed_dim=8, num_classes=2, hidden_dim=4, sparse=False)
    logits = model(tokens, offsets)
    assert logits.shape == (2, 2)


def test_one_training_step_and_error_collection():
    torch.manual_seed(0)
    vocab = build_vocab(TEXTS)
    dataset = ReviewDataset(TEXTS, LABELS, vocab)
    loader = make_loader(dataset, batch_size=2, shuffle=False)
    model = SentimentMLP(len(vocab), embed_dim=8, num_classes=2, hidden_dim=None, sparse=False)
    history = train_model(
        model,
        loader,
        loader,
        epochs=1,
        learning_rate=0.05,
        optimizer_name="sgd",
        device=torch.device("cpu"),
    )
    assert len(history["train_acc"]) == 1
    mistakes = collect_mistakes(model, loader, vocab, torch.device("cpu"), limit=2)
    assert mistakes["total"] == 4
    assert mistakes["wrong"] >= 0
    loss, acc = run_epoch(model, loader, torch.nn.CrossEntropyLoss(), torch.device("cpu"))
    assert 0.0 <= acc <= 1.0
    assert loss >= 0.0


def test_resolve_device_cpu_override():
    assert resolve_device("cpu").type == "cpu"
