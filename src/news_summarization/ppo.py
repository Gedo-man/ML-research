"""A compact sequence-level PPO loop for T5 summarization."""

from __future__ import annotations

import torch

from news_summarization.seq2seq import sequence_logprobs


def ppo_clip_loss(new_logp: torch.Tensor, old_logp: torch.Tensor, advantage: torch.Tensor, clip: float) -> torch.Tensor:
    ratio = torch.exp(new_logp - old_logp)
    unclipped = ratio * advantage
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantage
    return -torch.min(unclipped, clipped).mean()


def sample_summaries(model, tokenizer, prompts, device, max_source_length: int, max_summary_tokens: int) -> list[str]:
    encoded = tokenizer(
        list(prompts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_source_length,
    ).to(device)
    with torch.no_grad():
        generated = model.generate(
            **encoded,
            do_sample=True,
            top_k=50,
            temperature=1.0,
            max_new_tokens=max_summary_tokens,
        )
    return tokenizer.batch_decode(generated, skip_special_tokens=True)


def train_ppo(
    policy,
    reference,
    tokenizer,
    reward_fn,
    posts: list[str],
    *,
    steps: int,
    batch_size: int,
    learning_rate: float,
    clip: float,
    kl_coef: float,
    device: torch.device,
    max_source_length: int,
    max_summary_tokens: int,
) -> list[float]:
    policy.to(device)
    reference.to(device)
    reference.eval()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=learning_rate)
    history: list[float] = []
    if not posts:
        raise ValueError("PPO needs at least one training post")

    for step in range(steps):
        start = (step * batch_size) % len(posts)
        batch_posts = [posts[(start + i) % len(posts)] for i in range(batch_size)]
        prompts = ["summarize: " + post for post in batch_posts]
        policy.eval()
        summaries = sample_summaries(
            policy, tokenizer, prompts, device, max_source_length, max_summary_tokens
        )
        rewards = torch.tensor(
            [reward_fn(post, summary) for post, summary in zip(batch_posts, summaries)],
            dtype=torch.float32,
            device=device,
        )
        with torch.no_grad():
            old_logp = sequence_logprobs(
                policy, tokenizer, prompts, summaries, device, max_source_length, max_summary_tokens
            )
            ref_logp = sequence_logprobs(
                reference, tokenizer, prompts, summaries, device, max_source_length, max_summary_tokens
            )
        kl = old_logp - ref_logp
        adjusted = rewards - kl_coef * kl
        advantage = adjusted - adjusted.mean()
        policy.train()
        optimizer.zero_grad()
        new_logp = sequence_logprobs(
            policy, tokenizer, prompts, summaries, device, max_source_length, max_summary_tokens
        )
        loss = ppo_clip_loss(new_logp, old_logp, advantage, clip)
        loss.backward()
        optimizer.step()
        history.append(float(loss.item()))
    return history
