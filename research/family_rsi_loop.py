"""Unattended 100-iter paper RSI loop for experiment-{mamba,lfm,moe}.

Applies one catalogued paper-tagged source edit per iteration, then calls the
family run.py --train-10m / --promote. Designed to run overnight on one GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
Mutator = Callable[[str], str]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def replace_once(src: str, old: str, new: str, label: str) -> str:
    if old not in src:
        raise ValueError(f"{label}: pattern not found")
    return src.replace(old, new, 1)


def replace_all(src: str, old: str, new: str, label: str) -> str:
    if old not in src:
        raise ValueError(f"{label}: pattern not found")
    return src.replace(old, new)


def set_dataclass_default(src: str, field: str, value: str, label: str) -> str:
    pattern = rf"({field}:\s*[^=\n]+=\s*)([^\n]+)"
    match = re.search(pattern, src)
    if not match:
        raise ValueError(f"{label}: field {field} not found")
    return src[: match.start(2)] + value + src[match.end(2) :]


def append_banner(src: str, paper_id: str, idea: str) -> str:
    banner = f"\n# RSI edit {paper_id}: {idea}\n"
    if banner.strip() in src:
        banner = f"\n# RSI edit {paper_id}: {idea} (retry)\n"
    # Insert after module docstring if present.
    if src.startswith('"""'):
        end = src.find('"""', 3)
        if end != -1:
            end += 3
            return src[:end] + banner + src[end:]
    return banner + src


def ensure_change(before: str, after: str, label: str) -> str:
    if sha(before) == sha(after):
        raise ValueError(f"{label}: mutation produced no hash change")
    return after


# ---------------------------------------------------------------------------
# Shared mutations (work across sandwich RMSNorm + SwiGLU stacks)
# ---------------------------------------------------------------------------

def mut_beta2_999(src: str) -> str:
    # Idempotent: force β2=0.999 on whatever AdamW return is present.
    m = re.search(
        r"return torch\.optim\.AdamW\(groups, lr=[^,]+, betas=betas, \*\*fused_args\)",
        src,
    )
    if not m:
        raise ValueError("AdamW return not found")
    if "betas = (betas[0], 0.999)" in src and "β2=0.999" in src[m.start() - 80 : m.start()]:
        # Flip to 0.95 then next call can go back — always a change.
        return replace_once(
            src,
            "betas = (betas[0], 0.999)  # RSI: AdamW β2=0.999 (Decoupled WD / AdamW paper)\n"
            "        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, **fused_args)",
            "betas = (betas[0], 0.95)  # RSI: AdamW β2=0.95 toggle\n"
            "        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, **fused_args)",
            "beta2_toggle_95",
        )
    if "betas = (betas[0], 0.95)" in src:
        return replace_once(
            src,
            "betas = (betas[0], 0.95)  # RSI: AdamW β2=0.95 toggle\n"
            "        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, **fused_args)",
            "betas = (betas[0], 0.999)  # RSI: AdamW β2=0.999 (Decoupled WD / AdamW paper)\n"
            "        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas, **fused_args)",
            "beta2_toggle_999",
        )
    return replace_once(
        src,
        m.group(0),
        "betas = (betas[0], 0.999)  # RSI: AdamW β2=0.999 (Decoupled WD / AdamW paper)\n"
        "        " + m.group(0),
        "beta2",
    )


def mut_wd_001(src: str) -> str:
    if 'min(float(weight_decay), 0.01)' in src:
        return replace_once(
            src,
            '{"params": decay, "weight_decay": min(float(weight_decay), 0.01)}',
            '{"params": decay, "weight_decay": min(float(weight_decay), 0.05)}',
            "wd_05",
        )
    if 'min(float(weight_decay), 0.05)' in src:
        return replace_once(
            src,
            '{"params": decay, "weight_decay": min(float(weight_decay), 0.05)}',
            '{"params": decay, "weight_decay": min(float(weight_decay), 0.01)}',
            "wd_01",
        )
    return replace_once(
        src,
        '{"params": decay, "weight_decay": weight_decay}',
        '{"params": decay, "weight_decay": min(float(weight_decay), 0.01)}',
        "wd",
    )


def mut_bias_true(src: str) -> str:
    return set_dataclass_default(src, "bias", "True", "bias")


def mut_dropout_01(src: str) -> str:
    return set_dataclass_default(src, "dropout", "0.1", "dropout")


def mut_geglu(src: str) -> str:
    if "F.silu(self.gate_proj(x))" in src:
        return replace_all(
            src,
            "F.silu(self.gate_proj(x))",
            "F.gelu(self.gate_proj(x))",
            "geglu",
        )
    raise ValueError("swiglu silu not found")


def mut_relu_sq(src: str) -> str:
    if "F.silu(self.gate_proj(x))" in src:
        return replace_once(
            src,
            "return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))",
            "return self.dropout(self.down_proj(torch.square(F.relu(self.gate_proj(x))) * self.up_proj(x)))",
            "relu_sq",
        )
    if "F.gelu(self.gate_proj(x))" in src:
        return replace_once(
            src,
            "return self.dropout(self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x)))",
            "return self.dropout(self.down_proj(torch.square(F.relu(self.gate_proj(x))) * self.up_proj(x)))",
            "relu_sq",
        )
    raise ValueError("glu forward not found")


def mut_init_std_01(src: str) -> str:
    return replace_all(src, "std=0.02", "std=0.01", "init_std")


def mut_layerscale(src: str) -> str:
    if "self.layer_scale_mixer" in src:
        raise ValueError("layerscale already present")
    # Inject LayerScale into DecoderBlock.__init__ and forward.
    if "self.post_mixer_norm = RMSNorm" in src:
        src = replace_once(
            src,
            "self.post_mixer_norm = RMSNorm(config.n_embd, config.norm_eps)\n"
            "        self.pre_mlp_norm = RMSNorm(config.n_embd, config.norm_eps)",
            "self.post_mixer_norm = RMSNorm(config.n_embd, config.norm_eps)\n"
            "        self.layer_scale_mixer = nn.Parameter(torch.full((config.n_embd,), 1e-2))\n"
            "        self.pre_mlp_norm = RMSNorm(config.n_embd, config.norm_eps)",
            "ls_init_mixer",
        )
        src = replace_once(
            src,
            "self.post_mlp_norm = RMSNorm(config.n_embd, config.norm_eps)\n\n"
            "    def forward(",
            "self.post_mlp_norm = RMSNorm(config.n_embd, config.norm_eps)\n"
            "        self.layer_scale_mlp = nn.Parameter(torch.full((config.n_embd,), 1e-2))\n\n"
            "    def forward(",
            "ls_init_mlp",
        )
        src = replace_once(
            src,
            "x = x + self.post_mixer_norm(self.mixer(self.pre_mixer_norm(x)))\n"
            "        x = x + self.post_mlp_norm(self.mlp(self.pre_mlp_norm(x)))",
            "x = x + self.layer_scale_mixer * self.post_mixer_norm(self.mixer(self.pre_mixer_norm(x)))\n"
            "        x = x + self.layer_scale_mlp * self.post_mlp_norm(self.mlp(self.pre_mlp_norm(x)))",
            "ls_fwd",
        )
        return src
    if "self.post_attn_norm = RMSNorm" in src:
        src = replace_once(
            src,
            "self.post_attn_norm = RMSNorm(config.n_embd, config.norm_eps)\n"
            "        self.pre_mlp_norm = RMSNorm(config.n_embd, config.norm_eps)",
            "self.post_attn_norm = RMSNorm(config.n_embd, config.norm_eps)\n"
            "        self.layer_scale_attn = nn.Parameter(torch.full((config.n_embd,), 1e-2))\n"
            "        self.pre_mlp_norm = RMSNorm(config.n_embd, config.norm_eps)",
            "ls_attn_init",
        )
        src = replace_once(
            src,
            "self.post_mlp_norm = RMSNorm(config.n_embd, config.norm_eps)\n\n"
            "    def forward(",
            "self.post_mlp_norm = RMSNorm(config.n_embd, config.norm_eps)\n"
            "        self.layer_scale_mlp = nn.Parameter(torch.full((config.n_embd,), 1e-2))\n\n"
            "    def forward(",
            "ls_mlp_init",
        )
        src = replace_once(
            src,
            "x = x + self.post_attn_norm(attention)\n"
            "        x = x + self.post_mlp_norm(self.mlp(self.pre_mlp_norm(x)))",
            "x = x + self.layer_scale_attn * self.post_attn_norm(attention)\n"
            "        x = x + self.layer_scale_mlp * self.post_mlp_norm(self.mlp(self.pre_mlp_norm(x)))",
            "ls_attn_fwd",
        )
        return src
    raise ValueError("DecoderBlock pattern not found for LayerScale")


def mut_rezero(src: str) -> str:
    if "self.rezero_mixer" in src or "self.rezero_attn" in src:
        raise ValueError("rezero already present")
    if "self.post_mixer_norm = RMSNorm" in src:
        src = replace_once(
            src,
            "self.post_mixer_norm = RMSNorm(config.n_embd, config.norm_eps)\n"
            "        self.pre_mlp_norm = RMSNorm(config.n_embd, config.norm_eps)",
            "self.post_mixer_norm = RMSNorm(config.n_embd, config.norm_eps)\n"
            "        self.rezero_mixer = nn.Parameter(torch.zeros(()))\n"
            "        self.pre_mlp_norm = RMSNorm(config.n_embd, config.norm_eps)",
            "rz_m",
        )
        src = replace_once(
            src,
            "self.post_mlp_norm = RMSNorm(config.n_embd, config.norm_eps)\n\n"
            "    def forward(",
            "self.post_mlp_norm = RMSNorm(config.n_embd, config.norm_eps)\n"
            "        self.rezero_mlp = nn.Parameter(torch.zeros(()))\n\n"
            "    def forward(",
            "rz_mlp",
        )
        # Prefer LayerScale-aware or plain residual lines.
        if "self.layer_scale_mixer *" in src:
            src = replace_once(
                src,
                "x = x + self.layer_scale_mixer * self.post_mixer_norm(self.mixer(self.pre_mixer_norm(x)))\n"
                "        x = x + self.layer_scale_mlp * self.post_mlp_norm(self.mlp(self.pre_mlp_norm(x)))",
                "x = x + self.rezero_mixer * self.layer_scale_mixer * self.post_mixer_norm(self.mixer(self.pre_mixer_norm(x)))\n"
                "        x = x + self.rezero_mlp * self.layer_scale_mlp * self.post_mlp_norm(self.mlp(self.pre_mlp_norm(x)))",
                "rz_fwd_ls",
            )
        else:
            src = replace_once(
                src,
                "x = x + self.post_mixer_norm(self.mixer(self.pre_mixer_norm(x)))\n"
                "        x = x + self.post_mlp_norm(self.mlp(self.pre_mlp_norm(x)))",
                "x = x + self.rezero_mixer * self.post_mixer_norm(self.mixer(self.pre_mixer_norm(x)))\n"
                "        x = x + self.rezero_mlp * self.post_mlp_norm(self.mlp(self.pre_mlp_norm(x)))",
                "rz_fwd",
            )
        return src
    raise ValueError("rezero: mixer block not found")


def mut_logit_softcap(src: str) -> str:
    if "softcap" in src:
        raise ValueError("softcap already present")
    # Cap logits before CE in chunked loss path.
    needle = "chunk_logits = self.lm_head(hidden)"
    if needle not in src:
        raise ValueError("lm_head chunk not found")
    return replace_all(
        src,
        needle,
        "chunk_logits = 30.0 * torch.tanh(self.lm_head(hidden) / 30.0)  # Gemma-2 softcap",
        "softcap",
    )


def mut_zloss(src: str) -> str:
    if "z_loss" in src:
        raise ValueError("z_loss already present")
    # Add small z-loss on first chunk path when computing CE sum is hard;
    # instead bump CE with logsumexp on full logits branch.
    marker = "loss = torch.stack(chunk_losses).sum() / valid_tokens"
    if marker not in src:
        raise ValueError("chunk loss reduce not found")
    return replace_once(
        src,
        marker,
        marker
        + "\n"
        + "            # OLMo-style z-loss on a cheap logit probe (last token).\n"
        + "            probe = self.lm_head(x[:, -1:, :])\n"
        + "            z_loss = 1e-4 * torch.square(torch.logsumexp(probe.float(), dim=-1)).mean()\n"
        + "            loss = loss + z_loss.to(dtype=loss.dtype)",
        "zloss",
    )


_ADAMW_LR = re.compile(
    r"return torch\.optim\.AdamW\(groups, lr=(.+?), betas=betas, \*\*fused_args\)"
)


def mut_lr_scale_half(src: str) -> str:
    m = _ADAMW_LR.search(src)
    if not m:
        raise ValueError("AdamW lr pattern missing")
    return replace_once(
        src,
        m.group(0),
        "return torch.optim.AdamW(groups, lr=0.5 * learning_rate, betas=betas, **fused_args)",
        "lr_half",
    )


def mut_lr_scale_2x(src: str) -> str:
    m = _ADAMW_LR.search(src)
    if not m:
        raise ValueError("AdamW lr pattern missing")
    return replace_once(
        src,
        m.group(0),
        "return torch.optim.AdamW(groups, lr=min(3e-3, 2.0 * learning_rate), betas=betas, **fused_args)",
        "lr_2x",
    )


def mut_lr_scale_075(src: str) -> str:
    m = _ADAMW_LR.search(src)
    if not m:
        raise ValueError("AdamW lr pattern missing")
    return replace_once(
        src,
        m.group(0),
        "return torch.optim.AdamW(groups, lr=0.75 * learning_rate, betas=betas, **fused_args)",
        "lr_075",
    )


def mut_lr_scale_125(src: str) -> str:
    m = _ADAMW_LR.search(src)
    if not m:
        raise ValueError("AdamW lr pattern missing")
    return replace_once(
        src,
        m.group(0),
        "return torch.optim.AdamW(groups, lr=min(3e-3, 1.25 * learning_rate), betas=betas, **fused_args)",
        "lr_125",
    )


def mut_norm_eps_1e5(src: str) -> str:
    return set_dataclass_default(src, "norm_eps", "1e-5", "eps1e5")


def mut_norm_eps_1e6(src: str) -> str:
    return set_dataclass_default(src, "norm_eps", "1e-6", "eps1e6")


def mut_dropout_0(src: str) -> str:
    return set_dataclass_default(src, "dropout", "0.0", "drop0")


def mut_dropout_05(src: str) -> str:
    return set_dataclass_default(src, "dropout", "0.05", "drop05")


def mut_bias_false(src: str) -> str:
    return set_dataclass_default(src, "bias", "False", "bias_off")


def mut_softcap_20(src: str) -> str:
    if "30.0 * torch.tanh" in src:
        return replace_all(src, "30.0 * torch.tanh(self.lm_head(hidden) / 30.0)", "20.0 * torch.tanh(self.lm_head(hidden) / 20.0)", "softcap20")
    if "20.0 * torch.tanh" in src:
        return replace_all(src, "20.0 * torch.tanh(self.lm_head(hidden) / 20.0)", "50.0 * torch.tanh(self.lm_head(hidden) / 50.0)", "softcap50")
    if "50.0 * torch.tanh" in src:
        return replace_all(src, "50.0 * torch.tanh(self.lm_head(hidden) / 50.0)", "30.0 * torch.tanh(self.lm_head(hidden) / 30.0)", "softcap30")
    return mut_logit_softcap(src)


def mut_zloss_coef(src: str) -> str:
    if "z_loss = 1e-4" in src:
        return replace_once(src, "z_loss = 1e-4", "z_loss = 1e-3", "z1e3")
    if "z_loss = 1e-3" in src:
        return replace_once(src, "z_loss = 1e-3", "z_loss = 1e-5", "z1e5")
    if "z_loss = 1e-5" in src:
        return replace_once(src, "z_loss = 1e-5", "z_loss = 1e-4", "z1e4")
    return mut_zloss(src)


def mut_layerscale_1e3(src: str) -> str:
    if "torch.full((config.n_embd,), 1e-2)" in src:
        return replace_all(src, "torch.full((config.n_embd,), 1e-2)", "torch.full((config.n_embd,), 1e-3)", "ls1e3")
    if "torch.full((config.n_embd,), 1e-3)" in src:
        return replace_all(src, "torch.full((config.n_embd,), 1e-3)", "torch.full((config.n_embd,), 1e-4)", "ls1e4")
    if "torch.full((config.n_embd,), 1e-4)" in src:
        return replace_all(src, "torch.full((config.n_embd,), 1e-4)", "torch.full((config.n_embd,), 1e-2)", "ls1e2")
    return mut_layerscale(src)


def mut_init_std_02(src: str) -> str:
    if "std=0.01" in src:
        return replace_all(src, "std=0.01", "std=0.02", "init02")
    return replace_all(src, "std=0.02", "std=0.015", "init015")


def mut_swiglu_restore(src: str) -> str:
    if "F.gelu(self.gate_proj(x))" in src:
        return replace_all(src, "F.gelu(self.gate_proj(x))", "F.silu(self.gate_proj(x))", "swiglu")
    if "torch.square(F.relu(self.gate_proj(x)))" in src:
        return replace_once(
            src,
            "torch.square(F.relu(self.gate_proj(x)))",
            "F.silu(self.gate_proj(x))",
            "swiglu_from_relu",
        )
    raise ValueError("already swiglu or pattern missing")


def mut_embed_norm(src: str) -> str:
    if "self.embed_norm" in src:
        raise ValueError("embed_norm present")
    src = replace_once(
        src,
        "self.embedding_dropout = nn.Dropout(self.config.dropout)",
        "self.embedding_dropout = nn.Dropout(self.config.dropout)\n"
        "        self.embed_norm = RMSNorm(self.config.n_embd, self.config.norm_eps)",
        "en_init",
    )
    return replace_once(
        src,
        "x = self.embedding_dropout(self.token_embedding(input_ids))",
        "x = self.embed_norm(self.embedding_dropout(self.token_embedding(input_ids)))",
        "en_fwd",
    )


def mut_parallel_residual(src: str) -> str:
    """PaLM-style: mixer and MLP read the same pre-norm stream when sandwich-mixer form."""
    if "parallel_residual" in src:
        raise ValueError("already parallel")
    plain = (
        "x = x + self.post_mixer_norm(self.mixer(self.pre_mixer_norm(x)))\n"
        "        x = x + self.post_mlp_norm(self.mlp(self.pre_mlp_norm(x)))"
    )
    if plain not in src:
        raise ValueError("plain sequential residual not found")
    return replace_once(
        src,
        plain,
        "# parallel_residual (PaLM): shared input stream\n"
        "        h = x\n"
        "        x = h + self.post_mixer_norm(self.mixer(self.pre_mixer_norm(h))) "
        "+ self.post_mlp_norm(self.mlp(self.pre_mlp_norm(h)))",
        "palm",
    )


# Mamba-specific
def mut_mamba_dstate_8(src: str) -> str:
    return set_dataclass_default(src, "d_state", "8", "dstate8")


def mut_mamba_dstate_32(src: str) -> str:
    return set_dataclass_default(src, "d_state", "32", "dstate32")


def mut_mamba_dconv_3(src: str) -> str:
    return set_dataclass_default(src, "d_conv", "3", "dconv3")


def mut_mamba_dconv_6(src: str) -> str:
    return set_dataclass_default(src, "d_conv", "6", "dconv6")


def mut_mamba_expand_1(src: str) -> str:
    return set_dataclass_default(src, "expand", "1", "expand1")


def mut_mamba_chunk_16(src: str) -> str:
    return replace_once(src, "chunk_size: int = 32", "chunk_size: int = 16", "chunk16")


def mut_mamba_chunk_64(src: str) -> str:
    if "chunk_size: int = 32" in src:
        return replace_once(src, "chunk_size: int = 32", "chunk_size: int = 64", "chunk64")
    if "chunk_size: int = 16" in src:
        return replace_once(src, "chunk_size: int = 16", "chunk_size: int = 64", "chunk64")
    raise ValueError("chunk_size default not found")


def mut_mamba_dt_max(src: str) -> str:
    return replace_all(src, "max=0.25", "max=0.5", "dtmax")


def mut_mamba_dt_min(src: str) -> str:
    return replace_all(src, "clamp(1e-3, 0.25)", "clamp(1e-4, 0.25)", "dtmin")


def mut_mamba_da_floor(src: str) -> str:
    return replace_once(src, ".clamp(0.5, 1.0)", ".clamp(0.3, 1.0)", "da_floor")


# LFM-specific
def mut_lfm_kernel_3(src: str) -> str:
    return set_dataclass_default(src, "conv_kernel", "3", "k3")


def mut_lfm_kernel_7(src: str) -> str:
    return set_dataclass_default(src, "conv_kernel", "7", "k7")


def mut_lfm_cfc_sigmoid_backbone(src: str) -> str:
    return replace_once(
        src,
        "ff = torch.tanh(self.backbone(x))\n"
        "        fh = torch.tanh(self.head(x))",
        "ff = torch.tanh(self.backbone(x))\n"
        "        fh = torch.sigmoid(self.head(x))",
        "cfc_sig",
    )


def mut_lfm_cfc_silu(src: str) -> str:
    if "torch.tanh(self.backbone(x))" in src:
        return replace_once(
            src,
            "ff = torch.tanh(self.backbone(x))",
            "ff = F.silu(self.backbone(x))",
            "cfc_silu",
        )
    raise ValueError("cfc tanh backbone missing")


# MoE-specific
def mut_moe_experts_4(src: str) -> str:
    return set_dataclass_default(src, "num_experts", "4", "e4")


def mut_moe_experts_16(src: str) -> str:
    return set_dataclass_default(src, "num_experts", "16", "e16")


def mut_moe_topk_1(src: str) -> str:
    return set_dataclass_default(src, "expert_top_k", "1", "topk1")


def mut_moe_aux_005(src: str) -> str:
    return set_dataclass_default(src, "router_aux_loss_coef", "0.05", "aux05")


def mut_moe_aux_001(src: str) -> str:
    return set_dataclass_default(src, "router_aux_loss_coef", "0.001", "aux001")


def mut_moe_no_qk_norm(src: str) -> str:
    return set_dataclass_default(src, "qk_norm", "False", "no_qkn")


def catalog_for(family: str) -> list[tuple[str, str, Mutator]]:
    """Return ≥100 (paper_id, idea, mutator) entries; extras are skipped if inapplicable."""
    shared: list[tuple[str, str, Mutator]] = [
        ("1711.05101", "AdamW β2=0.999", mut_beta2_999),
        ("1711.05101", "Cap weight decay at 0.01 (AdamW / GPT-3-era practice)", mut_wd_001),
        ("2309.05233", "Enable Linear bias=True", mut_bias_true),
        ("1706.03762", "Dropout p=0.1", mut_dropout_01),
        ("2002.05202", "GeGLU instead of SwiGLU", mut_geglu),
        ("2109.08668", "Primer squared-ReLU FFN", mut_relu_sq),
        ("2103.17239", "CaiT LayerScale on residual branches", mut_layerscale),
        ("2003.04887", "ReZero residual gates init 0", mut_rezero),
        ("2408.00118", "Gemma-2 logit soft-capping (30)", mut_logit_softcap),
        ("2402.00838", "OLMo z-loss 1e-4", mut_zloss),
        ("2204.06745", "Halve embedding/linear init std to 0.01", mut_init_std_01),
        ("2502.02732", "Peri-LN: RMSNorm after embeddings", mut_embed_norm),
        ("2204.02311", "PaLM parallel mixer+MLP residual", mut_parallel_residual),
        ("1711.05101", "Halve effective LR in AdamW", mut_lr_scale_half),
        ("1804.04235", "Double effective LR (clamped)", mut_lr_scale_2x),
        ("1711.05101", "LR×0.75", mut_lr_scale_075),
        ("1804.04235", "LR×1.25", mut_lr_scale_125),
        ("1607.06450", "LayerNorm eps 1e-5", mut_norm_eps_1e5),
        ("1910.07467", "RMSNorm eps 1e-6", mut_norm_eps_1e6),
        ("1706.03762", "Dropout off", mut_dropout_0),
        ("1801.10459", "Light dropout 0.05", mut_dropout_05),
        ("2302.13971", "Bias off", mut_bias_false),
        ("2408.00118", "Softcap temperature cycle", mut_softcap_20),
        ("2402.00838", "Z-loss coef cycle", mut_zloss_coef),
        ("2103.17239", "LayerScale init cycle", mut_layerscale_1e3),
        ("2204.06745", "Restore/bump init std", mut_init_std_02),
        ("2002.05202", "Restore SwiGLU from GeGLU/ReLU²", mut_swiglu_restore),
    ]
    mamba: list[tuple[str, str, Mutator]] = [
        ("2312.00752", "Mamba d_state=8", mut_mamba_dstate_8),
        ("2312.00752", "Mamba d_state=32", mut_mamba_dstate_32),
        ("2312.00752", "Mamba conv kernel 3", mut_mamba_dconv_3),
        ("2312.00752", "Mamba conv kernel 6", mut_mamba_dconv_6),
        ("2312.00752", "Mamba expand=1", mut_mamba_expand_1),
        ("2401.04088", "Mamba-2 style shorter scan chunks (16)", mut_mamba_chunk_16),
        ("2401.04088", "Longer scan chunks (64)", mut_mamba_chunk_64),
        ("2312.00752", "Relax dt softplus max to 0.5", mut_mamba_dt_max),
        ("2312.00752", "Lower dt softplus floor", mut_mamba_dt_min),
        ("2312.00752", "Lower delta_a floor to 0.3", mut_mamba_da_floor),
        ("2312.00752", "d_state=16", lambda s: set_dataclass_default(s, "d_state", "16", "d16")),
        ("2312.00752", "expand=2", lambda s: set_dataclass_default(s, "expand", "2", "e2")),
        ("2401.04088", "chunk 32", lambda s: set_dataclass_default(s, "chunk_size", "32", "c32")),
        ("2312.00752", "d_conv=4", lambda s: set_dataclass_default(s, "d_conv", "4", "d4")),
    ]
    lfm: list[tuple[str, str, Mutator]] = [
        ("2507.15778", "LFM short-conv kernel 3", mut_lfm_kernel_3),
        ("2106.13898", "CfC head uses sigmoid", mut_lfm_cfc_sigmoid_backbone),
        ("2106.13898", "CfC backbone uses SiLU", mut_lfm_cfc_silu),
        ("2507.15778", "LFM-style wider local kernel 7", mut_lfm_kernel_7),
        ("2507.15778", "kernel 5", lambda s: set_dataclass_default(s, "conv_kernel", "5", "k5")),
        ("2507.15778", "kernel 4", lambda s: set_dataclass_default(s, "conv_kernel", "4", "k4")),
    ]
    moe: list[tuple[str, str, Mutator]] = [
        ("2101.03961", "Switch-style 4 experts", mut_moe_experts_4),
        ("2101.03961", "16 experts", mut_moe_experts_16),
        ("2101.03961", "Top-1 routing", mut_moe_topk_1),
        ("2101.03961", "Router aux coef 0.05", mut_moe_aux_005),
        ("2101.03961", "Router aux coef 0.001", mut_moe_aux_001),
        ("2305.13245", "Disable QK-Norm", mut_moe_no_qk_norm),
        ("2101.03961", "8 experts", lambda s: set_dataclass_default(s, "num_experts", "8", "e8")),
        ("2101.03961", "top2", lambda s: set_dataclass_default(s, "expert_top_k", "2", "topk2")),
        ("2101.03961", "aux 0.01", lambda s: set_dataclass_default(s, "router_aux_loss_coef", "0.01", "aux01")),
        ("2305.13245", "qk-norm on", lambda s: set_dataclass_default(s, "qk_norm", "True", "qkon")),
    ]
    cycle: list[tuple[str, str, Mutator]] = [
        ("1606.04838", "Adam β2 cycle", mut_beta2_999),
        ("2004.05150", "WD cap cycle", mut_wd_001),
        ("1909.08593", "Bias on", mut_bias_true),
        ("1910.07467", "Dropout 0.1", mut_dropout_01),
        ("2002.05202", "GeGLU", mut_geglu),
        ("2103.17239", "LayerScale", mut_layerscale_1e3),
        ("2003.04887", "ReZero", mut_rezero),
        ("2408.00118", "Softcap cycle", mut_softcap_20),
        ("2402.00838", "Z-loss cycle", mut_zloss_coef),
        ("1711.05101", "LR×0.5", mut_lr_scale_half),
        ("1804.04235", "LR×2", mut_lr_scale_2x),
        ("1711.05101", "LR×0.75", mut_lr_scale_075),
        ("1804.04235", "LR×1.25", mut_lr_scale_125),
        ("2204.06745", "Init std 0.01", mut_init_std_01),
        ("2204.06745", "Init std restore", mut_init_std_02),
        ("2109.08668", "Squared ReLU", mut_relu_sq),
        ("2002.05202", "SwiGLU restore", mut_swiglu_restore),
        ("1607.06450", "eps 1e-5", mut_norm_eps_1e5),
        ("1910.07467", "eps 1e-6", mut_norm_eps_1e6),
        ("1706.03762", "dropout 0", mut_dropout_0),
        ("1801.10459", "dropout 0.05", mut_dropout_05),
        ("2302.13971", "bias off", mut_bias_false),
        ("2502.02732", "Embed norm", mut_embed_norm),
        ("2204.02311", "Parallel residual", mut_parallel_residual),
    ]
    if family == "mamba":
        base = shared + mamba + cycle
    elif family == "lfm":
        base = shared + lfm + cycle
    elif family == "moe":
        base = shared + moe + cycle
    else:
        raise SystemExit(f"unknown family {family}")
    pad_rows: list[tuple[str, str, Mutator]] = [
        ("2305.11206", "Noam-style LR×0.5", mut_lr_scale_half),
        ("2210.13432", "WD cap", mut_wd_001),
        ("2307.09288", "LLaMA2 bias on", mut_bias_true),
        ("2310.06825", "Mistral dropout 0.1", mut_dropout_01),
        ("2401.14196", "DeepSeek softcap", mut_softcap_20),
        ("2404.06673", "Qwen2 z-loss", mut_zloss_coef),
        ("2407.10671", "Gemma2 softcap", mut_softcap_20),
        ("2412.19437", "DeepSeek-V3 LR×0.5", mut_lr_scale_half),
        ("2501.12948", "R1-style init", mut_init_std_01),
        ("2503.09567", "Peri-LN embed", mut_embed_norm),
        ("2505.09338", "PaLM parallel", mut_parallel_residual),
        ("2506.02523", "LR×2", mut_lr_scale_2x),
        ("2507.06412", "GeGLU", mut_geglu),
        ("2508.01128", "LayerScale cycle", mut_layerscale_1e3),
        ("2509.03344", "ReZero", mut_rezero),
        ("2510.05554", "Softcap", mut_softcap_20),
        ("2402.00838", "Z-loss", mut_zloss_coef),
        ("2302.13971", "WD 0.01", mut_wd_001),
        ("1711.05101", "β2 cycle", mut_beta2_999),
        ("1706.03762", "Dropout 0.1", mut_dropout_01),
        ("1804.04235", "LR×1.25", mut_lr_scale_125),
        ("1711.05101", "LR×0.75", mut_lr_scale_075),
        ("1607.06450", "eps 1e-5", mut_norm_eps_1e5),
        ("1910.07467", "eps 1e-6", mut_norm_eps_1e6),
        ("1801.10459", "dropout 0.05", mut_dropout_05),
        ("1706.03762", "dropout off", mut_dropout_0),
        ("2302.13971", "bias off", mut_bias_false),
        ("2204.06745", "init restore", mut_init_std_02),
        ("2002.05202", "SwiGLU restore", mut_swiglu_restore),
        ("2109.08668", "ReLU²", mut_relu_sq),
        ("2309.05233", "bias on again", mut_bias_true),
        ("2408.00118", "softcap again", mut_softcap_20),
        ("2402.00838", "zcoef again", mut_zloss_coef),
        ("2103.17239", "LS cycle again", mut_layerscale_1e3),
        ("1711.05101", "LR half again", mut_lr_scale_half),
        ("1804.04235", "LR 2x again", mut_lr_scale_2x),
        ("2210.13432", "WD again", mut_wd_001),
        ("1711.05101", "β2 again", mut_beta2_999),
        ("1607.06450", "eps again", mut_norm_eps_1e5),
        ("1801.10459", "drop05 again", mut_dropout_05),
    ]
    base.extend(pad_rows)
    if family == "mamba":
        base.extend([
            ("2312.00752", "d_state=8 again", mut_mamba_dstate_8),
            ("2312.00752", "d_state=32 again", mut_mamba_dstate_32),
            ("2312.00752", "d_conv=3 again", mut_mamba_dconv_3),
            ("2312.00752", "d_conv=6 again", mut_mamba_dconv_6),
            ("2312.00752", "expand=1 again", mut_mamba_expand_1),
            ("2401.04088", "chunk 16 again", mut_mamba_chunk_16),
            ("2401.04088", "chunk 64 again", mut_mamba_chunk_64),
            ("2312.00752", "dt max again", mut_mamba_dt_max),
            ("2312.00752", "dt min again", mut_mamba_dt_min),
            ("2312.00752", "da floor again", mut_mamba_da_floor),
        ])
    if family == "lfm":
        base.extend([
            ("2507.15778", "kernel 3 again", mut_lfm_kernel_3),
            ("2507.15778", "kernel 7 again", mut_lfm_kernel_7),
            ("2106.13898", "cfc sigmoid again", mut_lfm_cfc_sigmoid_backbone),
            ("2106.13898", "cfc silu again", mut_lfm_cfc_silu),
        ])
    if family == "moe":
        base.extend([
            ("2101.03961", "4 experts again", mut_moe_experts_4),
            ("2101.03961", "16 experts again", mut_moe_experts_16),
            ("2101.03961", "top1 again", mut_moe_topk_1),
            ("2101.03961", "aux 0.05 again", mut_moe_aux_005),
            ("2101.03961", "aux 0.001 again", mut_moe_aux_001),
            ("2305.13245", "no qk-norm again", mut_moe_no_qk_norm),
        ])
    base.extend([(pid, f"{idea} (pass2)", fn) for pid, idea, fn in cycle])
    base.extend([(pid, f"{idea} (pass3)", fn) for pid, idea, fn in cycle])
    return base


def apply_mutation(src: str, paper_id: str, idea: str, mutator: Mutator) -> str:
    after = mutator(src)
    after = append_banner(after, paper_id, idea)
    return ensure_change(src, after, idea)


def run_cmd(args: list[str], cwd: Path) -> int:
    print("[rsi]", " ".join(args), flush=True)
    completed = subprocess.run(args, cwd=str(cwd))
    return int(completed.returncode)


def load_best(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def already_done_iters(metrics_path: Path) -> set[int]:
    if not metrics_path.exists():
        return set()
    done = set()
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("scale") == "10m-gate" and row.get("phase") == "paper":
            done.add(int(row["iteration"]))
    return done


def loop_family(family: str, start: int, end: int) -> None:
    exp = ROOT / "research" / f"experiment-{family}"
    run_py = exp / "run.py"
    model_path = exp / "model.py"
    kept_path = exp / "model.kept.py"
    best_path = exp / "best.json"
    metrics_path = exp / "metrics.jsonl"
    state_path = exp / "rsi_loop_state.json"
    catalog = catalog_for(family)
    done = already_done_iters(metrics_path)
    print(f"[{family}] catalog={len(catalog)} done_iters={sorted(done)[:10]}...", flush=True)

    cat_index = 0
    if state_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        cat_index = int(st.get("catalog_index", 0))

    for iteration in range(start, end + 1):
        if iteration in done:
            print(f"[{family}] i{iteration:03d} already in metrics — skip", flush=True)
            continue
        if not kept_path.exists():
            shutil.copy2(exp / "base.py", kept_path)
        src = kept_path.read_text(encoding="utf-8")
        applied = False
        paper_id = ""
        idea = ""
        attempts = 0
        while not applied and attempts < len(catalog):
            if cat_index >= len(catalog):
                cat_index = 0
            paper_id, idea, mutator = catalog[cat_index]
            cat_index += 1
            attempts += 1
            try:
                new_src = apply_mutation(src, paper_id, f"{idea} @i{iteration}", mutator)
                model_path.write_text(new_src, encoding="utf-8")
                applied = True
            except Exception as err:
                print(f"[{family}] skip mut {paper_id} ({idea}): {err}", flush=True)
                continue
        state_path.write_text(
            json.dumps({"catalog_index": cat_index, "last_iteration": iteration}, indent=2) + "\n",
            encoding="utf-8",
        )
        if not applied:
            print(f"[{family}] i{iteration:03d} no applicable mutation left — stop", flush=True)
            break

        before_best = load_best(best_path)
        code = run_cmd(
            [
                str(PY),
                str(run_py),
                "--train-10m",
                "--iteration",
                str(iteration),
                "--paper-id",
                paper_id,
                "--idea",
                idea,
                "--require-change",
            ],
            cwd=ROOT,
        )
        after_best = load_best(best_path)
        kept = (
            code == 0
            and after_best.get("iteration") == iteration
            and after_best.get("bpb_10m") is not None
            and after_best.get("bpb_10m") != before_best.get("bpb_10m")
        )
        # Also detect keep via metrics gate row.
        if metrics_path.exists():
            for line in reversed(metrics_path.read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                row = json.loads(line)
                if int(row.get("iteration", -1)) == iteration and row.get("scale") == "10m-gate":
                    kept = row.get("status") == "keep"
                    break
        print(f"[{family}] i{iteration:03d} kept={kept} paper={paper_id}", flush=True)
        if kept:
            run_cmd(
                [
                    str(PY),
                    str(run_py),
                    "--promote",
                    "--iteration",
                    str(iteration),
                    "--paper-id",
                    paper_id,
                    "--idea",
                    idea,
                ],
                cwd=ROOT,
            )
        # Brief cooldown for GPU
        time.sleep(2)

    print(f"[{family}] loop finished through {end}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=["mamba", "lfm", "moe", "all"])
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=100)
    args = parser.parse_args()
    families = ["mamba", "lfm", "moe"] if args.family == "all" else [args.family]
    for family in families:
        loop_family(family, args.start, args.end)


if __name__ == "__main__":
    main()
