"""Render the archived Holdout_500 aggregates supplied with the release."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RATES = (10, 20, 30, 40)
METHODS = (
    ("V4J · BF16", "bf16", "#3059a6"),
    ("V4J · FP8 + CUDA Graph", "combo", "#00836e"),
)
METRICS = (
    ("Prefill", "prefill_ms", "o"),
    ("TTFT", "ttft_ms", "s"),
    ("End-to-end", "e2e_ms", "^"),
)


def load_results():
    source = ROOT / "results" / "holdout500-performance.csv"
    with source.open(encoding="utf-8-sig", newline="") as stream:
        return {row["config"]: row for row in csv.DictReader(stream)}


def values(rows, prefix, field):
    return [float(rows[f"{prefix}_{rate}"][field]) for rate in RATES]


def save(fig, stem):
    for ext in ("png", "svg"):
        output = ROOT / "assets" / f"{stem}.{ext}"
        fig.savefig(output, dpi=170)
        if ext == "svg":
            lines = output.read_text(encoding="utf-8").splitlines()
            output.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
    plt.close(fig)


def main():
    plt.rcParams.update({
        "font.size": 10,
        "svg.fonttype": "none",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.grid": True,
        "grid.alpha": .25,
        "axes.axisbelow": True,
        "legend.frameon": False,
    })
    rows = load_results()
    native = rows["native100"]
    subtitle = "Historical run · TextVQA Holdout_500 · RTX 5080 · batch size 1"

    fig, (accuracy, latency) = plt.subplots(1, 2, figsize=(10.7, 4.3), layout="constrained")
    for label, prefix, color in METHODS:
        accuracy.plot(RATES, values(rows, prefix, "accuracy_pct"),
                      marker="o", color=color, label=label)
        for metric, field, marker in METRICS:
            latency.plot(RATES, values(rows, prefix, f"{field}_p50"),
                         marker=marker, color=color, label=f"{label} · {metric}")
    accuracy.axhline(float(native["accuracy_pct"]), color="#424b57", linestyle="--",
                    label="Native BF16 · 100%")
    accuracy.set(title="TextVQA accuracy", ylabel="Accuracy (%)", xticks=RATES)
    accuracy.legend(loc="lower right")
    for metric, field, marker in METRICS:
        latency.scatter(100, float(native[f"{field}_p50"]), color="#424b57", marker=marker, s=40)
        latency.plot([], [], color="#424b57", marker=marker, label=metric)
    for _, prefix, color in METHODS:
        name = "V4J · BF16" if prefix == "bf16" else "V4J · FP8 + CUDA Graph"
        latency.plot([], [], color=color, label=name)
    handles, labels = latency.get_legend_handles_labels()
    latency.legend(handles[-5:], labels[-5:], fontsize=8, loc="center right")
    latency.set(title="Median request latency", ylabel="Milliseconds", xticks=[*RATES, 100])
    for ax in (accuracy, latency):
        ax.set_xlabel("Visual token retention (%)")
    fig.suptitle(subtitle, fontweight="bold")
    save(fig, "retention-tradeoff")

    fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.5), layout="constrained")
    for ax, (metric, field, marker) in zip(axes, METRICS, strict=True):
        for label, prefix, color in METHODS:
            ax.plot(RATES, values(rows, prefix, f"{field}_speedup_p50"),
                    label=label, color=color, marker=marker)
        ax.axhline(1, linestyle="--", color="#424b57", label="Native BF16 · 100%")
        ax.set(title=metric, xticks=RATES, xlabel="Visual token retention (%)")
    axes[0].set_ylabel("Median speedup (×)")
    axes[-1].legend(loc="lower right", bbox_to_anchor=(1, .09), fontsize=8)
    fig.suptitle(subtitle, fontweight="bold")
    save(fig, "median-speedup")

    fig, ax = plt.subplots(figsize=(7.0, 4.2), layout="constrained")
    for label, prefix, color in METHODS:
        xs = values(rows, prefix, "e2e_ms_p50")
        ys = values(rows, prefix, "accuracy_pct")
        ax.plot(xs, ys, label=label, color=color, marker="o")
        for rate, x, y in zip(RATES, xs, ys, strict=True):
            offset = (5, -13) if prefix == "combo" and rate != 10 else (5, 4)
            ax.annotate(f"{rate}%", (x, y), xytext=offset, textcoords="offset points", fontsize=8)
    ax.scatter(float(native["e2e_ms_p50"]), float(native["accuracy_pct"]),
               label="Native BF16 · 100%", marker="D", color="#424b57")
    ax.set(xlabel="Median end-to-end latency (ms)", ylabel="TextVQA accuracy (%)")
    ax.legend(loc="lower right")
    fig.suptitle(subtitle, fontweight="bold")
    save(fig, "accuracy-e2e")


if __name__ == "__main__":
    main()
