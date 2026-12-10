"""PARI decoder-only Transformer — PyTorch reference implementation.

This is the architecture PARI is actually trained with. It is deliberately
small and readable: token embeddings, rotary position embeddings, multi-head
causal self-attention, gated-free feed-forward blocks, LayerNorm and residual
connections, followed by a tied language-model head.

The same module is exported to ONNX (see export_onnx.py) and executed in the
browser by src/engine/model.ts through ONNX Runtime Web.

Shape conventions
-----------------
idx        : int64 [B, T]
past_k/v   : float32 [L, B, H, P, Dh]   (P >= 1; unused positions are masked)
present    : float32 [L, B, H, P+T, Dh]
attn_mask  : float32 [B, 1, T, P+T]     (0.0 keep, -inf masked) additive
pos_start  : int64 scalar               (absolute position of the first token)
logits     : float32 [B, T, vocab]
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PariConfig:
    vocab_size: int = 4096
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512
    max_seq_len: int = 192
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PariConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def build_rope(
    seq_len: int,
    head_dim: int,
    theta: float,
    offset: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotary position embedding cos/sin tables for `seq_len` positions."""
    inv_freq = 1.0 / (
        theta
        ** (
            torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
            / float(head_dim)
        )
    )
    pos = torch.arange(0, seq_len, device=device, dtype=torch.float32) + offset.to(
        torch.float32
    )
    freqs = torch.outer(pos, inv_freq)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of channels in x: [B, H, T, Dh]."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    y_even = x_even * c - x_odd * s
    y_odd = x_even * s + x_odd * c
    return torch.stack((y_even, y_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: PariConfig):
        super().__init__()
        self.cfg = cfg
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.scale = 1.0 / math.sqrt(cfg.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        past_k: Optional[torch.Tensor],
        past_v: Optional[torch.Tensor],
        pos_start: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        H, Dh = self.cfg.n_heads, self.cfg.head_dim

        qkv = self.qkv(x).view(B, T, 3, H, Dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        cos, sin = build_rope(T, Dh, self.cfg.rope_theta, pos_start, x.device, x.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past_k is not None and past_k.shape[2] > 0:
            k_all = torch.cat((past_k, k), dim=2)
            v_all = torch.cat((past_v, v), dim=2)
        else:
            k_all, v_all = k, v

        attn = torch.matmul(q, k_all.transpose(-1, -2)) * self.scale

        if attn_mask is not None:
            attn = attn + attn_mask
        else:
            # Training path: build a causal mask on the fly.
            total = attn.shape[-1]
            causal = torch.ones(T, total, device=x.device, dtype=torch.bool).tril(
                diagonal=total - T
            )
            attn = attn.masked_fill(~causal, float("-inf"))

        attn = F.softmax(attn.float(), dim=-1).to(x.dtype)
        y = torch.matmul(attn, v_all)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        # Return the *full* cache (past + current), which is what incremental
        # decoding and the exported ONNX graph expect.
        return self.proj(y), k_all, v_all


class FeedForward(nn.Module):
    def __init__(self, cfg: PariConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg: PariConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = FeedForward(cfg)

    def forward(self, x, past_k, past_v, pos_start, attn_mask):
        a, k, v = self.attn(self.ln1(x), past_k, past_v, pos_start, attn_mask)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, k, v


class PariLM(nn.Module):
    """The PARI language model: next-token prediction over its own vocabulary."""

    def __init__(self, cfg: PariConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # GPT-2 style scaled init for the residual output projections.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        past_k: Optional[torch.Tensor] = None,
        past_v: Optional[torch.Tensor] = None,
        pos_start: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ):
        if pos_start is None:
            pos_start = torch.zeros((), dtype=torch.int64, device=idx.device)

        x = self.tok_emb(idx)
        new_k: List[torch.Tensor] = []
        new_v: List[torch.Tensor] = []
        for i, block in enumerate(self.blocks):
            pk = past_k[i] if past_k is not None else None
            pv = past_v[i] if past_v is not None else None
            x, k, v = block(x, pk, pv, pos_start, attn_mask)
            new_k.append(k)
            new_v.append(v)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        if past_k is None:
            return logits, None, None
        return logits, torch.stack(new_k, dim=0), torch.stack(new_v, dim=0)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        eos_id: Optional[int] = None,
        greedy: bool = False,
    ) -> torch.Tensor:
        """Simple reference sampler used by tests/evaluate.py (no KV cache).

        ``greedy=True`` takes the argmax token at every step, which makes a run
        repeatable and lets training/score.py compare checkpoints on the same
        prompt without sampling noise.
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len :]
            logits, _, _ = self(idx_cond)
            logits = logits[:, -1, :].float() / max(temperature, 1e-5)
            if top_k > 0:
                kth = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1).values[
                    ..., -1, None
                ]
                logits = torch.where(logits < kth, float("-inf"), logits)
            probs = F.softmax(logits, dim=-1)
            if top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                remove = cumulative - sorted_probs > top_p
                sorted_probs = sorted_probs.masked_fill(remove, 0.0)
                probs = torch.zeros_like(probs).scatter_(
                    -1, sorted_idx, sorted_probs
                )
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            nxt = (
                torch.argmax(probs, dim=-1, keepdim=True)
                if greedy
                else torch.multinomial(probs, num_samples=1)
            )
            idx = torch.cat((idx, nxt), dim=1)
            if eos_id is not None and int(nxt[0, 0]) == eos_id:
                break
        return idx


class PariExport(nn.Module):
    """ONNX-export wrapper: always uses an explicit mask and KV cache tensors."""

    def __init__(self, model: PariLM):
        super().__init__()
        self.model = model

    def forward(self, input_ids, past_k, past_v, pos_start, attn_mask):
        logits, present_k, present_v = self.model(
            input_ids, past_k, past_v, pos_start, attn_mask
        )
        return logits, present_k, present_v
