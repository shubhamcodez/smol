"""Shared 10M-gate RSI runner for per-family experiment folders.

Each family dir (experiment-mamba, experiment-lfm, experiment-moe, …) owns its
own model.py / ledger / metrics. This module is the common train/keep/promote
logic, including detailed per-run logging.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loop import evaluate  # noqa: E402
from papers import append_row, paper_url, utc_now  # noqa: E402
from scale_experiment import SCALES, record_citation  # noqa: E402

KEEP_EPS = 0.01
PROMOTE_SCALES = [s for s in SCALES if s["name"] != "10m"]
ALL_SCALES = list(SCALES)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class FamilyExperiment:
    def __init__(
        self,
        *,
        exp_dir: Path,
        family: str,
        run_prefix: str,
        candidate_fn: Callable[[dict[str, Any]], dict[str, Any]],
        editor: str | None = None,
    ) -> None:
        self.exp = exp_dir.resolve()
        self.family = family
        self.run_prefix = run_prefix
        self.candidate_fn = candidate_fn
        self.editor = editor or family
        self.model_path = self.exp / "model.py"
        self.kept_path = self.exp / "model.kept.py"
        self.base_path = self.exp / "base.py"
        self.root_model = ROOT / "model.py"
        self.steps_path = self.exp / "steps.json"
        self.ledger_path = self.exp / "papers.tsv"
        self.metrics_path = self.exp / "metrics.jsonl"
        self.best_path = self.exp / "best.json"
        self.events_path = self.exp / "events.jsonl"
        self.journal_path = self.exp / "JOURNAL.md"
        self.report_path = self.exp / "report.md"
        self.artifacts = self.exp / "artifacts"
        self.logs_dir = self.exp / "logs"
        self.artifacts.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def require_steps(self) -> int:
        if not self.steps_path.exists():
            raise SystemExit(f"steps.json missing under {self.exp}")
        payload = json.loads(self.steps_path.read_text(encoding="utf-8"))
        steps = int(payload["steps"])
        if steps < 1:
            raise SystemExit("invalid steps")
        return steps

    def file_hash(self, path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def install_model(self, source: Path) -> None:
        shutil.copy2(source, self.root_model)

    def save_kept_model(self) -> None:
        shutil.copy2(self.root_model, self.kept_path)
        shutil.copy2(self.root_model, self.model_path)

    def restore_kept_model(self) -> None:
        source = self.kept_path if self.kept_path.exists() else self.model_path
        shutil.copy2(source, self.model_path)
        shutil.copy2(source, self.root_model)

    def append_metric(self, row: dict[str, Any]) -> None:
        row = {**row, "family": self.family, "timestamp_utc": _now()}
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")

    def append_event(self, event: str, **payload: Any) -> None:
        row = {"event": event, "family": self.family, "timestamp_utc": _now(), **payload}
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")

    def read_metrics(self) -> list[dict[str, Any]]:
        if not self.metrics_path.exists():
            return []
        return [
            json.loads(line)
            for line in self.metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def ensure_ledger(self) -> None:
        if self.ledger_path.exists():
            return
        self.ledger_path.write_text(
            "timestamp_utc\tarxiv_id\ttitle\tvenue\tyear\tstatus\tidea\trun_id\tnotes\turl\n",
            encoding="utf-8",
        )

    def load_best(self) -> dict[str, Any]:
        if self.best_path.exists():
            return json.loads(self.best_path.read_text(encoding="utf-8"))
        return {}

    def save_best(self, payload: dict[str, Any]) -> None:
        self.best_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def journal(self, text: str) -> None:
        stamp = _now()
        with self.journal_path.open("a", encoding="utf-8") as handle:
            handle.write(f"\n## {stamp}\n\n{text.rstrip()}\n")

    def scale_by_name(self, name: str) -> dict[str, Any]:
        for scale in SCALES:
            if scale["name"] == name:
                return scale
        raise SystemExit(f"unknown scale {name}")

    def train_one(
        self,
        *,
        iteration: int,
        phase: str,
        paper_id: str,
        idea: str,
        scale_name: str,
        steps: int,
        status_hint: str,
    ) -> dict[str, Any]:
        scale = self.scale_by_name(scale_name)
        candidate = self.candidate_fn(scale)
        run_id = f"{self.run_prefix}-i{iteration:03d}-{scale_name}"
        t0 = time.perf_counter()
        self.append_event(
            "train_start",
            iteration=iteration,
            phase=phase,
            scale=scale_name,
            steps=steps,
            run_id=run_id,
            paper_id=paper_id,
            idea=idea,
            learning_rate=candidate["learning_rate"],
            model_sha256=self.file_hash(self.root_model) if self.root_model.exists() else None,
        )
        print(
            f"[{self.family}] i{iteration} {phase} {scale_name} {steps} steps "
            f"lr={candidate['learning_rate']:.2e}",
            flush=True,
        )
        try:
            metrics = evaluate(
                self.exp / f"{run_id}-candidate.json",
                candidate,
                run_id,
                self.artifacts,
                max(float(steps) * 5.0, 600.0),
                "cuda",
                64,
                32,
                None,
                [paper_id] if paper_id else [],
                1337,
                max_steps=steps,
            )
            # Copy train_loss.jsonl summary into family logs/
            art = self.artifacts / run_id
            loss_src = art / "train_loss.jsonl"
            if loss_src.exists():
                dest = self.logs_dir / f"{run_id}-train_loss.jsonl"
                shutil.copy2(loss_src, dest)
            row = {
                "iteration": iteration,
                "phase": phase,
                "status": status_hint,
                "paper_id": paper_id,
                "idea": idea,
                "scale": scale_name,
                "steps": steps,
                "bpb": metrics.get("bpb"),
                "score": metrics.get("score"),
                "mean_benchmark_acc": metrics.get("mean_benchmark_acc"),
                "parameter_count": metrics.get("parameter_count"),
                "active_parameter_count": metrics.get("active_parameter_count"),
                "validation_loss": metrics.get("validation_loss"),
                "first_train_loss": metrics.get("first_train_loss"),
                "last_train_loss": metrics.get("last_train_loss"),
                "min_train_loss": metrics.get("min_train_loss"),
                "mean_train_loss": metrics.get("mean_train_loss"),
                "training_steps": metrics.get("training_steps"),
                "training_seconds": metrics.get("training_seconds"),
                "learning_rate": candidate["learning_rate"],
                "weight_decay": candidate["weight_decay"],
                "model_sha256": self.file_hash(self.root_model),
                "run_id": metrics.get("run_id"),
                "train_log": metrics.get("train_log"),
                "editor": self.editor,
                "wall_seconds": time.perf_counter() - t0,
            }
        except Exception as error:
            row = {
                "iteration": iteration,
                "phase": phase,
                "status": "crash",
                "paper_id": paper_id,
                "idea": str(error)[:500],
                "scale": scale_name,
                "steps": steps,
                "bpb": None,
                "parameter_count": scale["target"],
                "learning_rate": candidate["learning_rate"],
                "model_sha256": self.file_hash(self.root_model)
                if self.root_model.exists()
                else None,
                "editor": self.editor,
                "wall_seconds": time.perf_counter() - t0,
            }
            print(f"[{self.family}] crash {scale_name}: {error}", flush=True)
            self.append_event(
                "train_crash",
                iteration=iteration,
                scale=scale_name,
                run_id=run_id,
                error=str(error)[:500],
            )
        self.append_metric(row)
        self.append_event(
            "train_end",
            iteration=iteration,
            phase=phase,
            scale=scale_name,
            run_id=run_id,
            status=row.get("status"),
            bpb=row.get("bpb"),
            parameter_count=row.get("parameter_count"),
            active_parameter_count=row.get("active_parameter_count"),
            mean_train_loss=row.get("mean_train_loss"),
            last_train_loss=row.get("last_train_loss"),
            validation_loss=row.get("validation_loss"),
            wall_seconds=row.get("wall_seconds"),
        )
        return row

    @staticmethod
    def spearman(xs: list[float], ys: list[float]) -> float:
        def ranks(vals: list[float]) -> list[float]:
            order = sorted(range(len(vals)), key=lambda i: vals[i])
            rank = [0.0] * len(vals)
            i = 0
            while i < len(vals):
                j = i
                while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
                    j += 1
                avg = 0.5 * (i + j) + 1.0
                for k in range(i, j + 1):
                    rank[order[k]] = avg
                i = j + 1
            return rank

        rx, ry = ranks(xs), ranks(ys)
        n = len(xs)
        mx, my = sum(rx) / n, sum(ry) / n
        num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
        denx = math.sqrt(sum((a - mx) ** 2 for a in rx))
        deny = math.sqrt(sum((b - my) ** 2 for b in ry))
        if denx == 0 or deny == 0:
            return 0.0
        return num / (denx * deny)

    @staticmethod
    def slope_logparams_bpb(params: list[int], bpbs: list[float]) -> float:
        xs = [math.log(p) for p in params]
        ys = bpbs
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs)
        return num / den if den else 0.0

    def analyze_widths(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        ok = [
            row
            for row in rows
            if row.get("bpb") is not None
            and row.get("parameter_count") is not None
            and row.get("scale") not in {"summary", "all", "10m-gate"}
            and row.get("status") != "crash"
        ]
        ok = sorted(ok, key=lambda row: int(row["parameter_count"]))
        if len(ok) < 2:
            return {
                "spearman": None,
                "slope": None,
                "adjacent_ordered": None,
                "mean_bpb": None,
            }
        params = [int(row["parameter_count"]) for row in ok]
        bpbs = [float(row["bpb"]) for row in ok]
        adjacent_ok = all(bpbs[i] > bpbs[i + 1] for i in range(len(bpbs) - 1))
        return {
            "spearman": self.spearman([math.log(p) for p in params], bpbs),
            "slope": self.slope_logparams_bpb(params, bpbs),
            "adjacent_ordered": adjacent_ok,
            "mean_bpb": sum(bpbs) / len(bpbs),
            "bpb_by_scale": {row["scale"]: row["bpb"] for row in ok},
            "params_by_scale": {row["scale"]: row["parameter_count"] for row in ok},
            "train_loss_by_scale": {
                row["scale"]: row.get("last_train_loss") for row in ok
            },
        }

    def write_report(self, rows: list[dict[str, Any]], steps: int) -> None:
        by_iter: dict[int, list[dict[str, Any]]] = {}
        for row in rows:
            by_iter.setdefault(int(row["iteration"]), []).append(row)
        lines = [
            f"# {self.family} report (S={steps} steps, 10M-first gate)",
            "",
            f"Family: `{self.family}`. Editor: agent. Gate: 10M BPB; promote on keep.",
            "",
            "| Iter | Status | Paper | 10M BPB | mean BPB | Spearman | slope | last train loss |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
        for iteration in sorted(by_iter):
            group = by_iter[iteration]
            gate = next((r for r in group if r.get("scale") == "10m-gate"), None)
            summary = next((r for r in group if r.get("scale") == "summary"), None)
            head = gate or summary or group[0]
            bpb10 = next((r.get("bpb") for r in group if r.get("scale") == "10m"), None)
            train_loss = next(
                (r.get("last_train_loss") for r in group if r.get("scale") == "10m"),
                None,
            )
            status = head.get("status")
            mean = (summary or {}).get("mean_bpb")
            rho = (summary or {}).get("spearman")
            slope = (summary or {}).get("slope")
            lines.append(
                f"| {iteration} | {status} | {head.get('paper_id', '')} | "
                f"{'' if bpb10 is None else f'{float(bpb10):.4f}'} | "
                f"{'' if mean is None else f'{float(mean):.4f}'} | "
                f"{'' if rho is None else f'{float(rho):.3f}'} | "
                f"{'' if slope is None else f'{float(slope):.4f}'} | "
                f"{'' if train_loss is None else f'{float(train_loss):.4f}'} |"
            )
        lines.append("")
        self.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[{self.family}] wrote {self.report_path}", flush=True)

    def cmd_baseline(self, steps: int) -> None:
        self.ensure_ledger()
        if not self.model_path.exists():
            if not self.base_path.exists():
                raise SystemExit(f"missing {self.model_path} and {self.base_path}")
            shutil.copy2(self.base_path, self.model_path)
        self.install_model(self.model_path)
        self.journal(f"baseline start family={self.family} steps={steps}")
        row = self.train_one(
            iteration=0,
            phase="baseline",
            paper_id="",
            idea="base.py",
            scale_name="10m",
            steps=steps,
            status_hint="baseline",
        )
        bpb = row.get("bpb")
        if bpb is None or (isinstance(bpb, float) and bpb != bpb):
            raise SystemExit("baseline 10M failed (missing/NaN BPB)")
        self.save_kept_model()
        self.save_best(
            {
                "iteration": 0,
                "bpb_10m": float(bpb),
                "paper_id": "",
                "idea": "base.py",
                "model_sha256": row["model_sha256"],
                "family": self.family,
            }
        )
        self.append_metric(
            {
                "iteration": 0,
                "phase": "baseline",
                "status": "baseline",
                "paper_id": "",
                "idea": "base.py",
                "scale": "10m-gate",
                "steps": steps,
                "bpb": row["bpb"],
                "editor": self.editor,
            }
        )
        self.journal(
            f"baseline 10M BPB={row['bpb']:.4f} params={row.get('parameter_count')} "
            f"active={row.get('active_parameter_count')} "
            f"last_train_loss={row.get('last_train_loss')}"
        )
        print(f"[{self.family}] baseline 10M BPB={row['bpb']:.4f}", flush=True)

    def cmd_ladder(self, steps: int, iteration: int = 0) -> None:
        """Train every width once (smoke max-size path). No paper edit."""
        self.ensure_ledger()
        if not self.model_path.exists():
            shutil.copy2(self.base_path, self.model_path)
        self.install_model(self.model_path)
        self.journal(f"ladder start family={self.family} steps={steps} iteration={iteration}")
        rows = []
        for scale in ALL_SCALES:
            row = self.train_one(
                iteration=iteration,
                phase="ladder",
                paper_id="",
                idea="max-size ladder",
                scale_name=scale["name"],
                steps=steps,
                status_hint="ladder",
            )
            rows.append(row)
            bpb = row.get("bpb")
            bad = (
                row.get("status") == "crash"
                or bpb is None
                or (isinstance(bpb, float) and bpb != bpb)
            )
            if bad:
                self.journal(f"ladder ABORT at {scale['name']} bpb={bpb}")
                raise SystemExit(f"ladder failed at {scale['name']} (bpb={bpb})")
        stats = self.analyze_widths(rows)
        self.append_metric(
            {
                "iteration": iteration,
                "phase": "ladder",
                "status": "ladder",
                "paper_id": "",
                "idea": "max-size ladder",
                "scale": "summary",
                "steps": steps,
                "bpb": stats.get("mean_bpb"),
                "mean_bpb": stats.get("mean_bpb"),
                "spearman": stats.get("spearman"),
                "slope": stats.get("slope"),
                "adjacent_ordered": stats.get("adjacent_ordered"),
                "bpb_by_scale": stats.get("bpb_by_scale"),
                "params_by_scale": stats.get("params_by_scale"),
                "train_loss_by_scale": stats.get("train_loss_by_scale"),
                "editor": self.editor,
            }
        )
        # Seed best from 10M ladder if no best yet
        ten = next(r for r in rows if r["scale"] == "10m")
        if not self.load_best():
            self.save_kept_model()
            self.save_best(
                {
                    "iteration": iteration,
                    "bpb_10m": ten["bpb"],
                    "paper_id": "",
                    "idea": "ladder",
                    "model_sha256": ten["model_sha256"],
                    "family": self.family,
                }
            )
        self.journal(
            f"ladder done mean_bpb={stats.get('mean_bpb')} rho={stats.get('spearman')} "
            f"slope={stats.get('slope')} bpb_by_scale={stats.get('bpb_by_scale')}"
        )
        print(
            f"[{self.family}] ladder done mean_bpb={stats.get('mean_bpb')} "
            f"rho={stats.get('spearman')} slope={stats.get('slope')}",
            flush=True,
        )

    def cmd_train_10m(self, args: argparse.Namespace, steps: int) -> None:
        self.ensure_ledger()
        if not self.model_path.exists():
            raise SystemExit("model.py missing")
        self.install_model(self.model_path)
        after = self.file_hash(self.root_model)
        best = self.load_best()
        if args.require_change and best.get("model_sha256") == after:
            raise SystemExit("model hash unchanged vs best — noop; apply a real code edit")

        row = self.train_one(
            iteration=args.iteration,
            phase="paper",
            paper_id=args.paper_id,
            idea=args.idea,
            scale_name="10m",
            steps=steps,
            status_hint="pending",
        )
        if row.get("status") == "crash" or row.get("bpb") is None:
            self.restore_kept_model()
            self.append_metric(
                {
                    "iteration": args.iteration,
                    "phase": "paper",
                    "status": "crash",
                    "paper_id": args.paper_id,
                    "idea": args.idea,
                    "scale": "10m-gate",
                    "steps": steps,
                    "bpb": None,
                    "editor": self.editor,
                }
            )
            self._ledger(args, "rejected", "crash")
            self.journal(f"i{args.iteration} CRASH — restored kept")
            print(f"[{self.family}] CRASH — restored kept model", flush=True)
            return

        best_bpb = float(best["bpb_10m"]) if best.get("bpb_10m") is not None else None
        bpb = float(row["bpb"])
        improved = best_bpb is not None and bpb <= best_bpb - KEEP_EPS
        status = "keep" if improved else "discard"
        self.append_metric(
            {
                "iteration": args.iteration,
                "phase": "paper",
                "status": status,
                "paper_id": args.paper_id,
                "idea": args.idea,
                "scale": "10m-gate",
                "steps": steps,
                "bpb": bpb,
                "best_bpb_10m": best_bpb,
                "delta_bpb": None if best_bpb is None else bpb - best_bpb,
                "model_sha256": row["model_sha256"],
                "last_train_loss": row.get("last_train_loss"),
                "editor": self.editor,
            }
        )
        if improved:
            self.save_kept_model()
            self.save_best(
                {
                    "iteration": args.iteration,
                    "bpb_10m": bpb,
                    "paper_id": args.paper_id,
                    "idea": args.idea,
                    "model_sha256": row["model_sha256"],
                    "family": self.family,
                }
            )
            self._ledger(args, "applied", f"bpb_10m={bpb}")
            record_citation(
                {
                    "arxiv_id": args.paper_id,
                    "title": args.paper_id,
                    "year": "20" + args.paper_id[:2],
                },
                self.family,
                args.idea,
                "applied",
            )
            self.journal(
                f"i{args.iteration} KEEP paper={args.paper_id} bpb={bpb:.4f} "
                f"(best was {best_bpb:.4f}) idea={args.idea}"
            )
            print(
                f"[{self.family}] KEEP 10M BPB={bpb:.4f} (best was {best_bpb:.4f}, "
                f"Δ={bpb - best_bpb:+.4f}). Run --promote next.",
                flush=True,
            )
        else:
            self.restore_kept_model()
            self._ledger(args, "rejected", f"bpb_10m={bpb}")
            record_citation(
                {
                    "arxiv_id": args.paper_id,
                    "title": args.paper_id,
                    "year": "20" + args.paper_id[:2],
                },
                self.family,
                args.idea,
                "rejected",
            )
            delta = None if best_bpb is None else bpb - best_bpb
            self.journal(
                f"i{args.iteration} DISCARD paper={args.paper_id} bpb={bpb:.4f} "
                f"best={best_bpb} Δ={delta} idea={args.idea}"
            )
            print(
                f"[{self.family}] DISCARD 10M BPB={bpb:.4f} (best {best_bpb}, Δ={delta}). "
                f"Restored kept model.",
                flush=True,
            )

    def cmd_promote(self, args: argparse.Namespace, steps: int) -> None:
        self.ensure_ledger()
        self.install_model(self.model_path)
        rows = []
        for scale in PROMOTE_SCALES:
            row = self.train_one(
                iteration=args.iteration,
                phase="paper",
                paper_id=args.paper_id,
                idea=args.idea,
                scale_name=scale["name"],
                steps=steps,
                status_hint="keep",
            )
            rows.append(row)
            if row.get("status") == "crash":
                print(f"[{self.family}] promote aborted after crash", flush=True)
                break
        prior = [
            r
            for r in self.read_metrics()
            if int(r["iteration"]) == args.iteration and r.get("scale") == "10m"
        ]
        stats = self.analyze_widths(prior + rows)
        self.append_metric(
            {
                "iteration": args.iteration,
                "phase": "paper",
                "status": "keep",
                "paper_id": args.paper_id,
                "idea": args.idea,
                "scale": "summary",
                "steps": steps,
                "bpb": stats.get("mean_bpb"),
                "mean_bpb": stats.get("mean_bpb"),
                "spearman": stats.get("spearman"),
                "slope": stats.get("slope"),
                "adjacent_ordered": stats.get("adjacent_ordered"),
                "bpb_by_scale": stats.get("bpb_by_scale"),
                "editor": self.editor,
            }
        )
        self.journal(
            f"i{args.iteration} promote mean_bpb={stats.get('mean_bpb')} "
            f"rho={stats.get('spearman')} slope={stats.get('slope')}"
        )
        print(
            f"[{self.family}] promote done mean_bpb={stats.get('mean_bpb')} "
            f"rho={stats.get('spearman')} slope={stats.get('slope')}",
            flush=True,
        )

    def _ledger(self, args: argparse.Namespace, status: str, notes: str) -> None:
        self.ensure_ledger()
        append_row(
            self.ledger_path,
            {
                "timestamp_utc": utc_now(),
                "arxiv_id": args.paper_id,
                "title": getattr(args, "title", None) or args.paper_id,
                "venue": "",
                "year": str(getattr(args, "year", None) or ("20" + args.paper_id[:2])),
                "status": status,
                "idea": args.idea,
                "run_id": f"{self.run_prefix}-i{args.iteration:03d}",
                "notes": notes,
                "url": paper_url(args.paper_id),
            },
        )


def build_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--baseline", action="store_true", help="10M smoke / baseline")
    parser.add_argument(
        "--ladder",
        action="store_true",
        help="Train all widths 10M→200M once (max-size path check)",
    )
    parser.add_argument("--train-10m", action="store_true")
    parser.add_argument("--promote", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--iteration", type=int, default=0)
    parser.add_argument("--paper-id", default="")
    parser.add_argument("--idea", default="")
    parser.add_argument("--title", default="")
    parser.add_argument("--year", default="")
    parser.add_argument("--require-change", action="store_true")
    return parser


def run_main(exp: FamilyExperiment, description: str) -> None:
    parser = build_parser(description)
    args = parser.parse_args()
    steps = exp.require_steps()
    exp.exp.mkdir(parents=True, exist_ok=True)

    if args.report_only:
        exp.write_report(exp.read_metrics(), steps)
        return
    if args.baseline:
        exp.cmd_baseline(steps)
        exp.write_report(exp.read_metrics(), steps)
        return
    if args.ladder:
        exp.cmd_ladder(steps, iteration=args.iteration)
        exp.write_report(exp.read_metrics(), steps)
        return
    if args.train_10m:
        if not args.paper_id or not args.idea or args.iteration < 1:
            raise SystemExit("--train-10m needs --iteration >=1 --paper-id --idea")
        exp.cmd_train_10m(args, steps)
        exp.write_report(exp.read_metrics(), steps)
        return
    if args.promote:
        if not args.paper_id or not args.idea or args.iteration < 1:
            raise SystemExit("--promote needs --iteration >=1 --paper-id --idea")
        exp.cmd_promote(args, steps)
        exp.write_report(exp.read_metrics(), steps)
        return
    raise SystemExit("specify --baseline | --ladder | --train-10m | --promote | --report-only")
