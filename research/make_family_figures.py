"""Build corrected Experiment-2 figures for the paper (review fixes)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
DATA = json.loads((FIG / "review_fix_data.json").read_text(encoding="utf-8"))

ORDER = ["transformer", "mamba", "lfm", "moe"]
LABELS = {
    "transformer": "Transformer",
    "mamba": "Mamba",
    "lfm": "LFM hybrid",
    "moe": "MoE",
}
COLORS = {
    "transformer": "#1f4e79",
    "mamba": "#c45c26",
    "lfm": "#2a7f62",
    "moe": "#6b4c9a",
}
SCALES = ["10m", "50m", "100m", "150m", "200m"]

# Transformer ladder from ablations (also in family_results_body).
XFMR_LADDER = {
    "10m": 2.238,
    "50m": 2.157,
    "100m": 2.155,
    "150m": 2.125,
    "200m": 2.146,
}


def ladder_10m(family: str) -> float:
    if family == "transformer":
        return float(XFMR_LADDER["10m"])
    return float(DATA[family]["baselines"]["10m"])


def gate_curve(family: str):
    path = {
        "transformer": ROOT / "experiment2" / "metrics.jsonl",
        "mamba": ROOT / "experiment-mamba" / "metrics.jsonl",
        "lfm": ROOT / "experiment-lfm" / "metrics.jsonl",
        "moe": ROOT / "experiment-moe" / "metrics.jsonl",
    }[family]
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Plot curves from the gate's own start, but annotate ladder separately in bar chart.
    base = None
    for r in rows:
        if int(r.get("iteration", -1)) == 0 and r.get("scale") in {"10m", "10m-gate"} and r.get("bpb") is not None:
            if r.get("phase") == "baseline" or r.get("idea") == "base.py":
                base = float(r["bpb"])
                break
    if base is None:
        base = ladder_10m(family)
    xs, ys = [0], [base]
    best = base
    gates = [
        r
        for r in rows
        if r.get("scale") == "10m-gate" and r.get("phase") == "paper" and int(r.get("iteration", 0)) >= 1
    ]
    for r in sorted(gates, key=lambda z: int(z["iteration"])):
        if r.get("bpb") is None:
            continue
        bpb = float(r["bpb"])
        if r.get("status") == "keep":
            best = min(best, bpb)
        xs.append(int(r["iteration"]))
        ys.append(best)
    return xs, ys, base


def fig_curves():
    plt.figure(figsize=(7.2, 4.2))
    for key in ORDER:
        xs, ys, _ = gate_curve(key)
        plt.plot(xs, ys, label=LABELS[key], color=COLORS[key], linewidth=2.0)
        for k in DATA[key]["keeps"]:
            plt.scatter([k["iteration"]], [k["promo"]["10m"]], color=COLORS[key], s=28, zorder=3)
    plt.xlabel("Search iteration")
    plt.ylabel("Best 10M-gate BPB")
    plt.title("Experiment 2: best 10M BPB under matched steps (S=2048)")
    plt.legend(frameon=False)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG / "fig5_family_best_bpb.png", dpi=180)
    plt.close()


def fig_delta_from_zero():
    """Bar chart of ladder−champion at 10M; y-axis starts at 0 (no zoom)."""
    labels, deltas, cols = [], [], []
    for key in ORDER:
        ladder = ladder_10m(key)
        best = float(DATA[key]["best"]["bpb_10m"])
        labels.append(LABELS[key])
        deltas.append(ladder - best)
        cols.append(COLORS[key])
    plt.figure(figsize=(6.4, 3.8))
    bars = plt.bar(labels, deltas, color=cols)
    plt.ylim(0, max(deltas) * 1.18)
    for b, d, key in zip(bars, deltas, ORDER):
        plt.text(b.get_x() + b.get_width() / 2, d + 0.008, f"{d:.3f}", ha="center", fontsize=9)
        n = len(DATA[key]["keeps"])
        plt.text(b.get_x() + b.get_width() / 2, 0.012, f"{n} keeps", ha="center", fontsize=8, color="white")
    plt.ylabel(r"10M BPB improvement (ladder $-$ best)")
    plt.title("Experiment 2: gain over unmodified ladder")
    plt.grid(True, axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG / "fig7_family_delta_bpb.png", dpi=180)
    plt.close()


def fig_baseline_vs_champion():
    fams = ["transformer", "mamba", "lfm", "moe"]
    x = np.arange(len(SCALES))
    plt.figure(figsize=(8.0, 4.6))
    for key in fams:
        if key == "transformer":
            base = [XFMR_LADDER[s] for s in SCALES]
        else:
            base = [DATA[key]["baselines"].get(s, np.nan) for s in SCALES]
        champ_it = int(DATA[key]["best"]["iteration"])
        champ = next(k for k in DATA[key]["keeps"] if k["iteration"] == champ_it)
        win = [champ["promo"].get(s, np.nan) for s in SCALES]
        plt.plot(
            x,
            base,
            linestyle="--",
            marker="o",
            color=COLORS[key],
            alpha=0.55,
            label=f"{LABELS[key]} unmodified",
        )
        plt.plot(x, win, linestyle="-", marker="s", color=COLORS[key], label=f"{LABELS[key]} champion")
    plt.xticks(x, SCALES)
    plt.ylabel("BPB")
    plt.xlabel("Width")
    plt.title("Unmodified ladder vs champion keep (matched S=2048)")
    plt.legend(frameon=False, ncol=2, fontsize=8)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG / "fig6_family_champion_ladder.png", dpi=180)
    plt.close()


def fig_transfer_heatmap():
    rows_meta = []
    values = []
    for key in ORDER:
        if key == "transformer":
            base = XFMR_LADDER
        else:
            base = DATA[key]["baselines"]
        for k in DATA[key]["keeps"]:
            rows_meta.append(f"{LABELS[key]} i{k['iteration']}")
            values.append([(k["promo"].get(s, np.nan) - base.get(s, np.nan)) for s in SCALES])
    arr = np.array(values, dtype=float)
    plt.figure(figsize=(7.4, 6.2))
    im = plt.imshow(arr, aspect="auto", cmap="RdYlGn_r", vmin=-0.28, vmax=0.02)
    plt.colorbar(im, fraction=0.03, label=r"BPB $-$ unmodified (lower better)")
    plt.xticks(range(len(SCALES)), SCALES)
    plt.yticks(range(len(rows_meta)), rows_meta, fontsize=7)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if np.isfinite(arr[i, j]):
                plt.text(j, i, f"{arr[i, j]:+.3f}", ha="center", va="center", fontsize=6.5)
    plt.title("Each 10M keep vs unmodified model at every width")
    plt.tight_layout()
    plt.savefig(FIG / "fig8_keep_transfer_deltas.png", dpi=180)
    plt.close()


def fig_transfer_corr():
    """Scatter of same-seed then-best gains: 10M vs mean(50–200)."""
    g10, gmean, colors, labels = [], [], [], []
    for key in ORDER:
        if key == "transformer":
            cur = [XFMR_LADDER[s] for s in SCALES]
        else:
            cur = [DATA[key]["baselines"][s] for s in SCALES]
        for k in DATA[key]["keeps"]:
            promo = [k["promo"][s] for s in SCALES]
            gain = [cur[i] - promo[i] for i in range(5)]
            g10.append(gain[0])
            gmean.append(float(np.mean(gain[1:])))
            colors.append(COLORS[key])
            labels.append(key)
            cur = promo
    g10 = np.asarray(g10)
    gmean = np.asarray(gmean)
    r = float(np.corrcoef(g10, gmean)[0, 1])
    plt.figure(figsize=(5.6, 5.0))
    for key in ORDER:
        mask = [lab == key for lab in labels]
        plt.scatter(
            g10[mask],
            gmean[mask],
            c=COLORS[key],
            s=42,
            label=LABELS[key],
            zorder=3,
        )
    lo = min(g10.min(), gmean.min()) - 0.01
    hi = max(g10.max(), gmean.max()) + 0.01
    plt.plot([lo, hi], [lo, hi], color="0.5", linestyle="--", linewidth=1.0)
    plt.xlim(lo, hi)
    plt.ylim(lo, hi)
    plt.xlabel(r"Same-seed gain at 10M (then-best $-$ keep)")
    plt.ylabel(r"Mean gain at 50M–200M")
    plt.title(f"Transfer of keep gains (n=17, r={r:.2f})")
    plt.legend(frameon=False, fontsize=8)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG / "fig9_transfer_corr.png", dpi=180)
    plt.close()
    print(f"transfer corr r={r:.4f}")


def main():
    fig_curves()
    fig_delta_from_zero()
    fig_baseline_vs_champion()
    fig_transfer_heatmap()
    fig_transfer_corr()
    print("updated figures")


if __name__ == "__main__":
    main()
