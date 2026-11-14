"""Mamba-style selective SSM language model (pure PyTorch, no mamba_ssm).

Experiment-mamba baseline for pretraining RSI. Same ModelConfig / TransformerLM
surface as the transformer stack so fixed_benchmark.py can train it unchanged.

Block: RMSNorm → Selective SSM (Mamba) → RMSNorm → SwiGLU, sandwich residuals.
Scan is a sequential selective SSM (Gu & Dao 2023) implemented in PyTorch so it
runs without custom CUDA kernels on a 6GB laptop GPU.
"""
# RSI edit 2402.00838: Z-loss cycle @i46

# RSI edit 2502.02732: Peri-LN: RMSNorm after embeddings @i11

# RSI edit 2103.17239: CaiT LayerScale on residual branches @i7

# RSI edit 2302.13971: Cap weight decay at 0.01 (LLaMA-style) @i2

# RSI edit 1711.05101: AdamW β2=0.999 @i1


from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import NamedTuple, Optional, Sequence

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


KVCache = tuple[torch.Tensor, torch.Tensor]


class CausalLMOutput(NamedTuple):
    logits: Optional[torch.Tensor]
    loss: Optional[torch.Tensor]
    past_key_values: Optional[tuple[KVCache, ...]]


@dataclass
class ModelConfig:
    vocab_size: int = 50_304
    max_seq_len: int = 4_096
    n_layer: int = 24
    n_embd: int = 768
    n_head: int = 12
    n_kv_head: int = 4
    intermediate_size: int = 2_304
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    dt_rank: int = 0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    bias: bool = False
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")
        if self.vocab_size <= 0 or self.max_seq_len <= 0:
            raise ValueError("vocab_size and max_seq_len must be positive")
        if self.dt_rank <= 0:
            self.dt_rank = max(1, self.n_embd // 16)


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = x.float() * torch.rsqrt(variance + self.eps)
        return (normalized * self.weight.float()).to(dtype=x.dtype)


def _selective_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Chunkwise selective scan (stable pure-PyTorch stand-in for mamba_ssm).

    Full-length cumprod(delta_a) underflows at ≥50M width; scanning in short
    chunks from a zero state keeps values finite while preserving the selective
    SSM inductive bias inside each window.
    """
    dim = u.size(-1)
    n = a.size(-1)
    length = u.size(1)
    with torch.autocast(device_type=u.device.type, enabled=False):
        u32 = u.float()
        delta32 = delta.float().clamp(1e-3, 0.25)
        a32 = a.float()
        # Bound B/C so the recurrent drive cannot explode.
        b32 = b.float().clamp(-1.0, 1.0)
        c32 = c.float().clamp(-1.0, 1.0)
        d32 = d.float()
        # a negative ⇒ delta_a ∈ (0, 1]; keep it away from 0 for cumprod.
        delta_a = torch.exp(delta32.unsqueeze(-1) * a32.view(1, 1, dim, n)).clamp(0.5, 1.0)
        delta_b_u = delta32.unsqueeze(-1) * b32.unsqueeze(2) * u32.unsqueeze(-1)
        pieces: list[torch.Tensor] = []
        for start in range(0, length, chunk_size):
            end = min(start + chunk_size, length)
            da = delta_a[:, start:end]
            db = delta_b_u[:, start:end]
            p = torch.cumprod(da, dim=1).clamp_min(1e-3)
            h = p * torch.cumsum(db / p, dim=1)
            h = torch.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
            pieces.append(torch.einsum("bldn,bln->bld", h, c32[:, start:end]))
        y = torch.cat(pieces, dim=1) + u32 * d32
        return torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).to(dtype=u.dtype)


class MambaBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.d_inner = config.expand * config.n_embd
        self.dt_rank = config.dt_rank
        self.d_state = config.d_state
        self.in_proj = nn.Linear(config.n_embd, 2 * self.d_inner, bias=config.bias)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=config.d_conv,
            groups=self.d_inner,
            padding=config.d_conv - 1,
            bias=True,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * config.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        a = torch.arange(1, config.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        xz = self.in_proj(x)
        x_branch, z = xz.chunk(2, dim=-1)
        x_branch = x_branch.transpose(1, 2)
        x_branch = self.conv1d(x_branch)[:, :, :length]
        x_branch = x_branch.transpose(1, 2)
        x_branch = F.silu(x_branch)
        x_dbl = self.x_proj(x_branch)
        dt, b, c = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        dt = F.softplus(self.dt_proj(dt)).clamp(min=1e-3, max=0.25)
        # Mild decay eigenvalues; large |A| made delta_a→0 and NaN'd wide models.
        a = -torch.exp(self.A_log.float().clamp(-2.0, 0.5))
        y = _selective_scan(x_branch, dt, a, b, c, self.D)
        y = y * F.silu(z)
        return self.dropout(self.out_proj(y))


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.n_embd, config.intermediate_size, bias=config.bias)
        self.up_proj = nn.Linear(config.n_embd, config.intermediate_size, bias=config.bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.pre_mixer_norm = RMSNorm(config.n_embd, config.norm_eps)
        self.mixer = MambaBlock(config)
        self.post_mixer_norm = RMSNorm(config.n_embd, config.norm_eps)
        self.layer_scale_mixer = nn.Parameter(torch.full((config.n_embd,), 1e-2))
        self.pre_mlp_norm = RMSNorm(config.n_embd, config.norm_eps)
        self.mlp = SwiGLU(config)
        self.post_mlp_norm = RMSNorm(config.n_embd, config.norm_eps)
        self.layer_scale_mlp = nn.Parameter(torch.full((config.n_embd,), 1e-2))

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[KVCache]]:
        del past_key_value, use_cache
        x = x + self.layer_scale_mixer * self.post_mixer_norm(self.mixer(self.pre_mixer_norm(x)))
        x = x + self.layer_scale_mlp * self.post_mlp_norm(self.mlp(self.pre_mlp_norm(x)))
        return x, None


class TransformerLM(nn.Module):
    def __init__(self, config: Optional[ModelConfig] = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        self.token_embedding = nn.Embedding(self.config.vocab_size, self.config.n_embd)
        self.embedding_dropout = nn.Dropout(self.config.dropout)
        self.embed_norm = RMSNorm(self.config.n_embd, self.config.norm_eps)
        self.blocks = nn.ModuleList(DecoderBlock(self.config) for _ in range(self.config.n_layer))
        self.final_norm = RMSNorm(self.config.n_embd, self.config.norm_eps)
        self.lm_head = nn.Linear(self.config.n_embd, self.config.vocab_size, bias=False)
        self.gradient_checkpointing = False
        self.apply(self._init_weights)
        if self.config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def get_num_active_params(self) -> int:
        return self.get_num_params()

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_key_values: Optional[Sequence[KVCache]] = None,
        use_cache: bool = False,
        last_token_only: bool = False,
        return_logits: bool = True,
        loss_chunk_size: Optional[int] = None,
    ) -> CausalLMOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        batch_size, sequence_len = input_ids.shape
        del batch_size
        if sequence_len > self.config.max_seq_len:
            raise ValueError("sequence length exceeds max_seq_len")
        del past_key_values

        x = self.embed_norm(self.embedding_dropout(self.token_embedding(input_ids)))
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(
                    lambda hidden, module=block: module(hidden)[0],
                    x,
                    use_reentrant=False,
                )
            else:
                x, _ = block(x)

        x = self.final_norm(x)
        if last_token_only and targets is None:
            x = x[:, -1:, :]

        loss = None
        logits: Optional[torch.Tensor] = None
        if targets is not None and loss_chunk_size is not None:
            chunk_losses = []
            for start in range(0, x.size(1), loss_chunk_size):
                end = min(start + loss_chunk_size, x.size(1))
                hidden_chunk = x[:, start:end, :]
                target_chunk = targets[:, start:end]

                def compute_chunk_loss(hidden: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
                    chunk_logits = self.lm_head(hidden)
                    return F.cross_entropy(
                        chunk_logits.reshape(-1, chunk_logits.size(-1)),
                        labels.reshape(-1),
                        ignore_index=-1,
                        reduction="sum",
                    )

                if self.training and torch.is_grad_enabled():
                    chunk_loss = checkpoint(
                        compute_chunk_loss, hidden_chunk, target_chunk, use_reentrant=False
                    )
                else:
                    chunk_loss = compute_chunk_loss(hidden_chunk, target_chunk)
                chunk_losses.append(chunk_loss)
            valid_tokens = (targets != -1).sum().clamp_min(1)
            loss = torch.stack(chunk_losses).sum() / valid_tokens
            # OLMo-style z-loss on a cheap logit probe (last token).
            probe = self.lm_head(x[:, -1:, :])
            z_loss = 1e-4 * torch.square(torch.logsumexp(probe.float(), dim=-1)).mean()
            loss = loss + z_loss.to(dtype=loss.dtype)
            if return_logits:
                logits = self.lm_head(x)
        else:
            logits = self.lm_head(x)
            if targets is not None:
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=-1,
                )

        return CausalLMOutput(logits=logits, loss=loss, past_key_values=None)

    def configure_optimizer(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: tuple[float, float] = (0.9, 0.95),
        device_type: str = "cuda",
    ) -> torch.optim.AdamW:
        decay, no_decay = [], []
        for parameter in self.parameters():
            if not parameter.requires_grad:
                continue
            (decay if parameter.ndim >= 2 else no_decay).append(parameter)
        groups = [
            {"params": decay, "weight_decay": min(float(weight_decay), 0.01)},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        fused_args = {"fused": True} if fused_available and device_type == "cuda" else {}
        betas = (betas[0], 0.999)  # RSI: AdamW β2=0.999 (Decoupled WD / AdamW paper)
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, **fused_args)


Hybrid1BConfig = ModelConfig
Hybrid1B = TransformerLM
