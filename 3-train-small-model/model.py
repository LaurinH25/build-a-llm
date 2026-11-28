"""A tiny GPT-style causal transformer (decoder only).

The model sees a sequence of token IDs and, at every position, outputs a
score (logit) for every token in the vocabulary: "how likely is this token
to come next?". Training pushes those scores towards the real next token.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Each token looks at itself and the tokens BEFORE it (never after)."""

    def __init__(self, d_model, n_heads, context_len, dropout):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)  # queries, keys, values
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = dropout
        # Lower-triangular mask: position t may only attend to positions <= t.
        mask = torch.tril(torch.ones(context_len, context_len, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, context_len, context_len), persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        att = F.softmax(att, dim=-1)
        att = F.dropout(att, p=self.dropout, training=self.training)

        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class Block(nn.Module):
    """One transformer layer: attention (tokens talk) + MLP (tokens think)."""

    def __init__(self, d_model, n_heads, context_len, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, context_len, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, context_len=64, d_model=128, n_layers=2, n_heads=4, dropout=0.1):
        super().__init__()
        self.config = dict(
            vocab_size=vocab_size,
            context_len=context_len,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
        )
        self.context_len = context_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)   # token ID -> vector
        self.pos_emb = nn.Embedding(context_len, d_model)  # position -> vector
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, context_len, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)          # vector -> next-token scores

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))

        loss = None
        if targets is not None:
            # Cross-entropy: how surprised the model is by the real next token.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, generator=None, on_token=None):
    """Sample one token at a time and append it (autoregressive generation).

    idx:       (1, T) tensor of internal token IDs (the sentence beginning)
    on_token:  optional callback, called with each new internal ID as it appears
    """
    was_training = model.training
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.context_len:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1, generator=generator)
        idx = torch.cat([idx, next_id], dim=1)
        if on_token is not None:
            on_token(next_id.item())
    if was_training:
        model.train()
    return idx
