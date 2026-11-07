"""One full pass over the training shard, then the full labeled benchmarks.

This is the run after search. It does not use the 60-second budget.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import traceback

from fixed_benchmark import _Usage, _token_label, choose_training_backend
from pretrain_eval import (
    bits_per_byte_from_token_nll,
    evaluate_mcq_accuracy,
    load_benchmark_items,
    overall_score,
)
from token_dataset import default_shard_paths
from tokenizer_gpt2 import decode_tokens


ROOT = Path(__file__).resolve().parent


def load_architecture(path: Path) -> Any:
    name = "kept_architecture_" + path.parent.name
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def scheduled_lr(step: int, total: int, peak: float) -> float:
    warmup = max(1, int(0.05 * total))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return peak * (0.1 + 0.9 * cosine)


def set_lr(optimizer: torch.optim.Optimizer, learning_rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def window(data: np.memmap, start: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    chunk = np.asarray(data[start : start + seq_len + 1], dtype=np.int64)
    tokens = torch.from_numpy(chunk).to(device=device, non_blocking=True)
    return tokens[:-1].unsqueeze(0).contiguous(), tokens[1:].unsqueeze(0).contiguous()


def train_epoch(
    model: torch.nn.Module,
    data: np.memmap,
    candidate: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    seq_len = int(candidate["max_seq_len"])
    steps = (len(data) - 1) // seq_len
    if steps < 1:
        raise RuntimeError("training shard is shorter than one sequence")
    model.train()
    peak = float(candidate["learning_rate"])
    optimizer = model.configure_optimizer(
        weight_decay=float(candidate["weight_decay"]),
        learning_rate=peak,
        betas=(float(candidate["beta1"]), float(candidate["beta2"])),
        device_type=device.type,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    usage = _Usage()
    if device.type == "cuda":
        torch.cuda.synchronize()
    clock = time.perf_counter()
    for step in range(steps):
        learning_rate = scheduled_lr(step, steps, peak)
        set_lr(optimizer, learning_rate)
        inputs, targets = window(data, step * seq_len, seq_len, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            result = model(inputs, targets=targets, return_logits=False, loss_chunk_size=min(128, seq_len))
        if result.loss is None:
            raise RuntimeError("training step did not return a loss")
        scaler.scale(result.loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step % 1000 == 0 or step + 1 == steps:
            gpu_line, cpu = usage.snapshot(device)
            elapsed = time.perf_counter() - clock
            print(
                f"  step {step + 1}/{steps}  "
                f"data {_token_label((step + 1) * seq_len)}/{_token_label(len(data))}  "
                f"lr {learning_rate:.2e}  {gpu_line}  "
                f"{(step + 1) / max(elapsed, 1e-6):.2f} it/s",
                flush=True,
            )
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - clock
    return {
        "training_steps": float(steps),
        "tokens": float(steps * seq_len),
        "training_seconds": elapsed,
    }


@torch.inference_mode()
def full_bpb(model: torch.nn.Module, data: np.memmap, seq_len: int, device: torch.device) -> dict[str, float]:
    model.eval()
    steps = (len(data) - 1) // seq_len
    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0
    for step in range(steps):
        inputs, targets = window(data, step * seq_len, seq_len, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            output = model(inputs, targets=targets, return_logits=False, loss_chunk_size=min(256, seq_len))
        if output.loss is None:
            raise RuntimeError("validation requires a loss")
        n_tokens = int(targets.numel())
        total_nll += float(output.loss.detach().float().item()) * n_tokens
        total_tokens += n_tokens
        for row in targets.detach().cpu().tolist():
            total_bytes += len(decode_tokens([int(token) for token in row]).encode("utf-8", errors="replace"))
        if step % 500 == 0 or step + 1 == steps:
            print(f"  val {step + 1}/{steps}", flush=True)
    return {
        "bpb": bits_per_byte_from_token_nll(total_nll, total_tokens, max(total_bytes, 1)),
        "validation_loss": total_nll / max(total_tokens, 1),
        "tokens_evaluated": float(total_tokens),
    }


def run_scale(name: str, device: torch.device) -> None:
    scale_dir = ROOT / "scales" / name
    architecture = scale_dir / "architecture.py"
    # candidate.json is the trial in progress. best.json is the last keep.
    candidate_path = scale_dir / "best.json"
    out_dir = scale_dir / "final"
    done = out_dir / "metrics.json"
    if done.exists():
        report = json.loads(done.read_text(encoding="utf-8"))
        print(
            f"[{name}] skip  score {report['score']:.4f}  bpb {report['bpb']:.4f}  "
            f"acc {100.0 * report['mean_benchmark_acc']:.1f}%",
            flush=True,
        )
        return
    if not architecture.exists() or not candidate_path.exists():
        raise FileNotFoundError(f"{name} has no kept architecture yet")
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    module = load_architecture(architecture)
    torch.manual_seed(int(candidate["seed"]))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(candidate["seed"]))
    config = module.ModelConfig(
        vocab_size=50_304,
        max_seq_len=int(candidate["max_seq_len"]),
        n_layer=int(candidate["n_layer"]),
        n_embd=int(candidate["n_embd"]),
        n_head=int(candidate["n_head"]),
        n_kv_head=int(candidate["n_kv_head"]),
        intermediate_size=int(candidate["intermediate_size"]),
    )
    model = module.TransformerLM(config).to(device)
    if model.get_num_params() > 80_000_000:
        model.gradient_checkpointing_enable()
    shards = default_shard_paths(ROOT)
    train_data = np.memmap(shards.train, dtype=np.uint16, mode="r")
    val_data = np.memmap(shards.val, dtype=np.uint16, mode="r")
    print(f"[{name}] full pretrain  {len(train_data)} train tokens", flush=True)
    trained = train_epoch(model, train_data, candidate, device)
    measured = full_bpb(model, val_data, int(candidate["max_seq_len"]), device)
    items = load_benchmark_items(10**9, seed=1337)
    print(f"[{name}] full benchmarks  {len(items)} questions", flush=True)
    parameter_count = int(model.get_num_params())
    if device.type == "cuda":
        torch.cuda.empty_cache()
    # Same quiz as the search. The batch size does not change the accuracy.
    quiz_batch = 8 if parameter_count > 180_000_000 else 32
    try:
        quiz = evaluate_mcq_accuracy(model, items, device, batch_size=quiz_batch)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        if device.type == "cuda":
            torch.cuda.empty_cache()
        quiz = evaluate_mcq_accuracy(model, items, device, batch_size=1)
    score = overall_score(measured["bpb"], quiz["mean_benchmark_acc"], parameter_count)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "candidate": candidate}, out_dir / "model.pt")
    report = {
        "scale": name,
        "score": score,
        "bpb": measured["bpb"],
        "validation_loss": measured["validation_loss"],
        "mean_benchmark_acc": quiz["mean_benchmark_acc"],
        "task_accuracy": quiz["task_accuracy"],
        "examples_evaluated": quiz["examples_evaluated"],
        "parameter_count": parameter_count,
        "bench_term": 2.0 * (1.0 - quiz["mean_benchmark_acc"]),
        "parameter_term": 1e-9 * parameter_count,
        **trained,
        "val_tokens": measured["tokens_evaluated"],
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[{name}] score {score:.4f}  bpb {measured['bpb']:.4f}  "
        f"acc {quiz['mean_benchmark_acc']:.1%}  steps {int(trained['training_steps'])}",
        flush=True,
    )


def search_is_running() -> bool:
    import psutil

    for proc in psutil.process_iter(["cmdline"]):
        command = proc.info.get("cmdline") or []
        if any("scale_experiment.py" in part for part in command):
            return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scales", default="10m,50m,100m,150m,200m")
    args = parser.parse_args()
    if search_is_running():
        raise SystemExit("scale_experiment.py is running; the full pretrain waits until that process exits")
    if choose_training_backend("cuda") != "cuda":
        raise RuntimeError("the final pretrain requires CUDA")
    device = torch.device("cuda")
    for name in [part.strip() for part in args.scales.split(",") if part.strip()]:
        try:
            run_scale(name, device)
        except Exception as exc:
            crash = ROOT / "scales" / name / "final" / "crash.txt"
            crash.parent.mkdir(parents=True, exist_ok=True)
            crash.write_text(traceback.format_exc(), encoding="utf-8")
            print(f"[{name}] crashed: {exc}", flush=True)
            raise


if __name__ == "__main__":
    main()
