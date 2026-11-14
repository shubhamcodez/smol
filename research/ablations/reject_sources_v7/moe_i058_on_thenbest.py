"""Mixture-of-Experts decoder LM for experiment-moe.

GQA + RoPE attention with a sparse SwiGLU MoE FFN (8 experts, top-2).
Expert width is intermediate_size // top_k so active FFN FLOPs ≈ dense SwiGLU.
Total params are higher; get_num_active_params() reports the matched active count.
"""
# RSI edit 2401.14196: DeepSeek softcap @i58

# RSI edit 1606.04838: Adam β2 cycle @i34

# RSI edit 2502.02732: Peri-LN: RMSNorm after embeddings @i10

# RSI edit 2103.17239: CaiT LayerScale on residual branches @i6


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
    num_experts: int = 8
    expert_top_k: int = 2
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    bias: bool = False
    tie_embeddings: bool = True
    qk_norm: bool = True
    router_aux_loss_coef: float = 0.01

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")
        if (self.n_embd // self.n_head) % 2 != 0:
            raise ValueError("attention head size must be even for RoPE")
        if self.vocab_size <= 0 or self.max_seq_len <= 0:
            raise ValueError("vocab_size and max_seq_len must be positive")
        if self.expert_top_k > self.num_experts:
            raise ValueError("expert_top_k cannot exceed num_experts")


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = x.float() * torch.rsqrt(variance + self.eps)
        return (normalized * self.weight.float()).to(dtype=x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def cos_sin(
        self, positions: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        frequencies = torch.outer(positions.float(), self.inv_freq.float())
        angles = torch.cat((frequencies, frequencies), dim=-1)
        return angles.cos().to(dtype=dtype), angles.sin().to(dtype=dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    return (x * cos) + (_rotate_half(x) * sin)


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = config.n_embd // config.n_head
        self.kv_groups = config.n_head // config.n_kv_head
        self.dropout = config.dropout
        self.q_proj = nn.Linear(config.n_embd, config.n_head * self.head_dim, bias=config.bias)
        self.k_proj = nn.Linear(config.n_embd, config.n_kv_head * self.head_dim, bias=config.bias)
        self.v_proj = nn.Linear(config.n_embd, config.n_kv_head * self.head_dim, bias=config.bias)
        self.o_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.rope = RotaryEmbedding(self.head_dim, config.rope_theta)
        self.q_norm = RMSNorm(self.head_dim, config.norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, config.norm_eps) if config.qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[KVCache]]:
        batch_size, sequence_len, _ = x.shape
        past_len = 0 if past_key_value is None else past_key_value[0].size(2)
        q = self.q_proj(x).view(batch_size, sequence_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, sequence_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, sequence_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        positions = torch.arange(past_len, past_len + sequence_len, device=x.device)
        cos, sin = self.rope.cos_sin(positions, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        if past_key_value is not None:
            past_k, past_v = past_key_value
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)
        present = (k, v) if use_cache else None
        attention_mask = None
        is_causal = past_len == 0
        if past_len > 0:
            query_positions = past_len + torch.arange(sequence_len, device=x.device)
            key_positions = torch.arange(k.size(2), device=x.device)
            attention_mask = (key_positions[None, :] <= query_positions[:, None])[None, None, :, :]
        dropout_p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            enable_gqa=self.n_head != self.n_kv_head,
        )
        y = y.transpose(1, 2).contiguous().view(batch_size, sequence_len, -1)
        return self.resid_dropout(self.o_proj(y)), present


class ExpertSwiGLU(nn.Module):
    def __init__(self, n_embd: int, intermediate: int, bias: bool, dropout: float) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(n_embd, intermediate, bias=bias)
        self.up_proj = nn.Linear(n_embd, intermediate, bias=bias)
        self.down_proj = nn.Linear(intermediate, n_embd, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class MoESwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.expert_top_k
        # Active FFN width ≈ dense intermediate_size (top_k * expert_width).
        self.expert_hidden = max(64, config.intermediate_size // config.expert_top_k)
        self.router = nn.Linear(config.n_embd, config.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                ExpertSwiGLU(
                    config.n_embd, self.expert_hidden, config.bias, config.dropout
                )
                for _ in range(config.num_experts)
            ]
        )
        self.aux_loss_coef = config.router_aux_loss_coef
        self.last_aux_loss: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        flat = x.reshape(-1, dim)
        logits = self.router(flat)
        gates = F.softmax(logits.float(), dim=-1).to(dtype=x.dtype)
        top_val, top_idx = torch.topk(gates, self.top_k, dim=-1)
        top_val = top_val / top_val.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        # Load-balancing aux (Switch Transformer style), stored for training add-on.
        density = gates.mean(dim=0)
        fraction = F.one_hot(top_idx, self.num_experts).float().mean(dim=(0, 1))
        self.last_aux_loss = self.num_experts * torch.sum(density * fraction)

        out = flat.new_zeros(flat.shape)
        for expert_id, expert in enumerate(self.experts):
            mask = top_idx == expert_id
            if not mask.any():
                continue
            token_ids, slot_ids = torch.where(mask)
            weights = top_val[token_ids, slot_ids].unsqueeze(-1)
            out[token_ids] = out[token_ids] + weights * expert(flat[token_ids])
        return out.view(batch, length, dim)


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.pre_attn_norm = RMSNorm(config.n_embd, config.norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.post_attn_norm = RMSNorm(config.n_embd, config.norm_eps)
        self.layer_scale_attn = nn.Parameter(torch.full((config.n_embd,), 1e-2))
        self.pre_mlp_norm = RMSNorm(config.n_embd, config.norm_eps)
        self.mlp = MoESwiGLU(config)
        self.post_mlp_norm = RMSNorm(config.n_embd, config.norm_eps)
        self.layer_scale_mlp = nn.Parameter(torch.full((config.n_embd,), 1e-2))

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[KVCache]]:
        attention, present = self.attn(
            self.pre_attn_norm(x), past_key_value=past_key_value, use_cache=use_cache
        )
        x = x + self.layer_scale_attn * self.post_attn_norm(attention)
        x = x + self.layer_scale_mlp * self.post_mlp_norm(self.mlp(self.pre_mlp_norm(x)))
        return x, present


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
        std = 0.02 / math.sqrt(2 * self.config.n_layer)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=std)
            for expert in block.mlp.experts:
                nn.init.normal_(expert.down_proj.weight, mean=0.0, std=std)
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
        """Approx active params: shared + one-expert-worth of MoE (× top_k)."""
        total = 0
        for name, parameter in self.named_parameters():
            n = parameter.numel()
            if ".experts." in name:
                # Count only top_k / num_experts of expert params as active.
                total += n * self.config.expert_top_k / self.config.num_experts
            else:
                total += n
        return int(total)

    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False

    def _aux_loss(self) -> Optional[torch.Tensor]:
        aux = []
        for block in self.blocks:
            if block.mlp.last_aux_loss is not None:
                aux.append(block.mlp.last_aux_loss)
        if not aux:
            return None
        return self.config.router_aux_loss_coef * torch.stack(aux).mean()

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
        past_len = 0 if past_key_values is None else past_key_values[0][0].size(2)
        if past_len + sequence_len > self.config.max_seq_len:
            raise ValueError("sequence length exceeds max_seq_len")
        if past_key_values is not None and len(past_key_values) != len(self.blocks):
            raise ValueError("past_key_values must contain one KV cache per layer")

        x = self.embed_norm(self.embedding_dropout(self.token_embedding(input_ids)))
        presents: list[KVCache] = []
        for layer_index, block in enumerate(self.blocks):
            layer_past = None if past_key_values is None else past_key_values[layer_index]
            if self.gradient_checkpointing and self.training:
                x = checkpoint(
                    lambda hidden, module=block: module(hidden, use_cache=False)[0],
                    x,
                    use_reentrant=False,
                )
                present = None
            else:
                x, present = block(x, past_key_value=layer_past, use_cache=use_cache)
            if present is not None:
                presents.append(present)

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
            aux = self._aux_loss()
            if aux is not None and self.training:
                loss = loss + aux.to(dtype=loss.dtype)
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
                aux = self._aux_loss()
                if aux is not None and self.training:
                    loss = loss + aux.to(dtype=loss.dtype)
        return CausalLMOutput(
            logits=logits,
            loss=loss,
            past_key_values=tuple(presents) if use_cache else None,
        )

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
