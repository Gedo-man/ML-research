"""EmbeddingBag MLP used for IMDB sentiment."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SentimentMLP(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        num_classes: int,
        hidden_dim: int | None = None,
        sparse: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding = nn.EmbeddingBag(vocab_size, embed_dim, sparse=sparse)
        if hidden_dim is None:
            self.output = nn.Linear(embed_dim, num_classes)
            self.hidden = None
        else:
            self.hidden = nn.Linear(embed_dim, hidden_dim)
            self.output = nn.Linear(hidden_dim, num_classes)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        initrange = 0.5
        self.embedding.weight.data.uniform_(-initrange, initrange)
        self.output.weight.data.uniform_(-initrange, initrange)
        self.output.bias.data.zero_()
        if self.hidden is not None:
            self.hidden.weight.data.uniform_(-initrange, initrange)
            self.hidden.bias.data.zero_()

    def forward(self, tokens: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(tokens, offsets)
        if self.hidden is None:
            return self.output(embedded)
        return self.output(F.relu(self.hidden(embedded)))
