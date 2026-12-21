"""Tokenization, vocabulary, dataset, and collation for IMDB reviews."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import torch
from torch.utils.data import Dataset


UNK_TOKEN = "<unk>"
UNK_INDEX = 0


def tokenize(text: str) -> list[str]:
    """Whitespace tokenizer used by the original IMDB experiment."""
    return text.split()


def build_vocab(
    texts: Iterable[str],
    min_freq: int = 1,
    max_vocab: int | None = None,
) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(tokenize(text))
    items = [(word, freq) for word, freq in counter.most_common() if freq >= min_freq]
    if max_vocab is not None:
        items = items[: max(0, max_vocab - 1)]
    vocab = {word: index + 1 for index, (word, _) in enumerate(items)}
    vocab[UNK_TOKEN] = UNK_INDEX
    return vocab


def encode_text(text: str, vocab: dict[str, int]) -> list[int]:
    return [vocab.get(token, UNK_INDEX) for token in tokenize(text)]


def decode_ids(token_ids: Sequence[int], vocab: dict[str, int]) -> str:
    inverse = {index: word for word, index in vocab.items()}
    return " ".join(inverse.get(int(idx), UNK_TOKEN) for idx in token_ids)


class ReviewDataset(Dataset):
    def __init__(self, texts: Sequence[str], labels: Sequence[int], vocab: dict[str, int]):
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        self.texts = list(texts)
        self.labels = [int(label) for label in labels]
        self.vocab = vocab

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[int, torch.Tensor]:
        token_ids = encode_text(self.texts[idx], self.vocab)
        if not token_ids:
            token_ids = [UNK_INDEX]
        return self.labels[idx], torch.tensor(token_ids, dtype=torch.int64)


def collate_batch(batch: Sequence[tuple[int, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    labels = torch.tensor([label for label, _ in batch], dtype=torch.int64)
    sequences = [tokens for _, tokens in batch]
    offsets = [0]
    for tokens in sequences[:-1]:
        offsets.append(offsets[-1] + int(tokens.numel()))
    packed = torch.cat(sequences)
    return labels, packed, torch.tensor(offsets, dtype=torch.int64)


def load_imdb_splits(dataset_name: str = "imdb") -> tuple[list[str], list[int], list[str], list[int]]:
    from datasets import load_dataset

    dataset = load_dataset(dataset_name)
    train_texts = list(dataset["train"]["text"])
    train_labels = [int(label) for label in dataset["train"]["label"]]
    test_texts = list(dataset["test"]["text"])
    test_labels = [int(label) for label in dataset["test"]["label"]]
    return train_texts, train_labels, test_texts, test_labels
