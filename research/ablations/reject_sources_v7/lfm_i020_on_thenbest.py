"""Liquid / LFM-style hybrid LM for experiment-lfm.

Not classical LTC ODE nets. Baseline is LFM2-inspired: gated short depthwise
conv mixer + CfC-style input-dependent blend + SwiGLU MLP, sandwich RMSNorm.
Same ModelConfig / TransformerLM surface as the transformer stack.
"""
# RSI edit 2408.00118: Softcap temperature cycle @i20

# RSI edit 2502.02732: Peri-LN: RMSNorm after embeddings @i11

# RSI edit 2103.17239: CaiT LayerScale on residual branches @i7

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
    conv_kernel: int = 4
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


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = x.float() * torch.rsqrt(variance + self.eps)
        return (normalized * self.weight.float()).to(dtype=x.dtype)


class GatedShortConv(nn.Module):
    """LFM2-like gated short conv: depthwise causal conv + pointwise gate."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = config.n_embd
        self.in_proj = nn.Linear(hidden, 2 * hidden, bias=config.bias)
        self.dwconv = nn.Conv1d(
            hidden,
            hidden,
            kernel_size=config.conv_kernel,
            groups=hidden,
            padding=config.conv_kernel - 1,
            bias=True,
        )
        self.out_proj = nn.Linear(hidden, hidden, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        u, v = self.in_proj(x).chunk(2, dim=-1)
        u = self.dwconv(u.transpose(1, 2))[:, :, :length].transpose(1, 2)
        y = F.silu(u) * v
        return self.dropout(self.out_proj(y))


class CfCMix(nn.Module):
    """Closed-form continuous-time inspired blend (Hasani et al. / CfC)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = config.n_embd
        self.backbone = nn.Linear(hidden, hidden, bias=config.bias)
        self.head = nn.Linear(hidden, hidden, bias=config.bias)
        self.tau = nn.Linear(hidden, hidden, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ff = torch.tanh(self.backbone(x))
        fh = torch.tanh(self.head(x))
        # Input-dependent time constant in (0, 1); interpolate backbone ↔ head.
        gate = torch.sigmoid(self.tau(x))
        y = gate * ff + (1.0 - gate) * fh
        return self.dropout(y)


class LiquidMixer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.local = GatedShortConv(config)
        self.cfc = CfCMix(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cfc(self.local(x))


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
        self.mixer = LiquidMixer(config)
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
        _, sequence_len = input_ids.shape
        if sequence_len > self.config.max_seq_len:
            raise ValueError("sequence length exceeds max_seq_len")
        del past_key_values, use_cache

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
                    chunk_logits = 30.0 * torch.tanh(self.lm_head(hidden) / 30.0)  # Gemma-2 softcap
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
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        fused_args = {"fused": True} if fused_available and device_type == "cuda" else {}
        betas = (betas[0], 0.999)  # RSI: AdamW β2=0.999 (Decoupled WD / AdamW paper)
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, **fused_args)


Hybrid1BConfig = ModelConfig
Hybrid1B = TransformerLM
