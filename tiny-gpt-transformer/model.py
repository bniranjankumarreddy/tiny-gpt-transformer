import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import config


class CharTokenizer:
    def __init__(self, text):
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for i, c in enumerate(chars)}

    def encode(self, s):
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.head_dim = config.EMBED_DIM // config.NUM_HEADS
        self.W_q = nn.Linear(config.EMBED_DIM, config.EMBED_DIM)
        self.W_k = nn.Linear(config.EMBED_DIM, config.EMBED_DIM)
        self.W_v = nn.Linear(config.EMBED_DIM, config.EMBED_DIM)
        self.W_o = nn.Linear(config.EMBED_DIM, config.EMBED_DIM)

    def split_heads(self, t):
        B, T, _ = t.shape
        return t.view(B, T, config.NUM_HEADS, self.head_dim).transpose(1, 2)

    def forward(self, x):
        B, T, D = x.shape
        Q = self.split_heads(self.W_q(x))
        K = self.split_heads(self.W_k(x))
        V = self.split_heads(self.W_v(x))

        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.head_dim)

        # hide future characters
        future = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(future, float("-inf"))

        out = F.softmax(scores, dim=-1) @ V
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.W_o(out)


class PositionalEncoding(nn.Module):
    def __init__(self):
        super().__init__()
        pe = torch.zeros(config.BLOCK_SIZE, config.EMBED_DIM)
        pos = torch.arange(config.BLOCK_SIZE).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, config.EMBED_DIM, 2).float() * -(math.log(10000.0) / config.EMBED_DIM))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = MultiHeadAttention()
        self.norm1 = nn.LayerNorm(config.EMBED_DIM)
        self.ff = nn.Sequential(
            nn.Linear(config.EMBED_DIM, config.FF_DIM),
            nn.ReLU(),
            nn.Linear(config.FF_DIM, config.EMBED_DIM),
        )
        self.norm2 = nn.LayerNorm(config.EMBED_DIM)
        self.dropout = nn.Dropout(config.DROPOUT)

    def forward(self, x):
        x = self.norm1(x + self.dropout(self.attn(x)))
        x = self.norm2(x + self.dropout(self.ff(x)))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, config.EMBED_DIM)
        self.pos_enc = PositionalEncoding()
        self.blocks = nn.Sequential(*[TransformerBlock() for _ in range(config.NUM_LAYERS)])
        self.to_vocab = nn.Linear(config.EMBED_DIM, vocab_size)

    def forward(self, x):
        x = self.pos_enc(self.embed(x))
        return self.to_vocab(self.blocks(x))
