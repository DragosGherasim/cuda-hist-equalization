import csv
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results")
OUTPUT_IMG = RESULTS_DIR / "scalability_c3.png"

STYLE_MAP = {
    "naive": ("GPU Naive", "#1f77b4", "#ff7f0e"),
    "opt": ("GPU Shared Mem", "#2ca02c", "#d62728"),
    "opt2": ("GPU Opt 2", "#9467bd", "#8c564b"),
}

def load_and_average(csv_path: Path):
    grouped = defaultdict(list)
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (int(row["width"]), int(row["height"]), int(row["pixels"]))
            grouped[key].append(row)

    results = []
    for (w, h, pixels), rows in sorted(grouped.items(), key=lambda x: x[0][2]):
        n = len(rows)
        avg_cpu = sum(float(r["cpu_ms"]) for r in rows) / n
        avg_e2e = sum(float(r["gpu_total_ms"]) for r in rows) / n
        avg_kernel = sum(float(r["kernel_ms"]) for r in rows) / n
        mp = pixels / (1024 * 1024)
        results.append({
            "mp": mp,
            "label": f"{mp:.0f} MP\n({w}x{h})",
            "speedup_e2e": avg_cpu / avg_e2e,
            "speedup_kernel": avg_cpu / avg_kernel,
        })
    return results

def main():
    if not RESULTS_DIR.exists():
        raise FileNotFoundError(f"Directory '{RESULTS_DIR}/' was not found.")

    csv_files = sorted(RESULTS_DIR.glob("results_*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No 'results_*.csv' files found in '{RESULTS_DIR}/'."
        )

    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=150)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.2, label="CPU Baseline (1.0x)")

    max_y = 1.0
    x_ticks = []
    x_labels = []

    for csv_path in csv_files:
        # Extract variant key: results/results_naive.csv -> "naive"
        variant_key = csv_path.stem.replace("results_", "")
        display_name, color_kernel, color_e2e = STYLE_MAP.get(
            variant_key, (f"GPU {variant_key}", "#1f77b4", "#ff7f0e")
        )

        data = load_and_average(csv_path)
        xs = [d["mp"] for d in data]
        sp_kernel = [d["speedup_kernel"] for d in data]
        sp_e2e = [d["speedup_e2e"] for d in data]

        if not x_ticks:
            x_ticks = xs
            x_labels = [d["label"] for d in data]

        max_y = max(max_y, max(sp_kernel), max(sp_e2e))

        ax.plot(xs, sp_kernel, marker="o", linewidth=2.2, color=color_kernel,
                label=f"{display_name} (Kernel-only)")
        ax.plot(xs, sp_e2e, marker="s", linewidth=2.2, color=color_e2e,
                label=f"{display_name} (End-to-End, incl. H2D+D2H)")

        for x_val, yk, ye in zip(xs, sp_kernel, sp_e2e):
            ax.annotate(f"{yk:.2f}x", (x_val, yk), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8.5, color=color_kernel)
            ax.annotate(f"{ye:.2f}x", (x_val, ye), textcoords="offset points",
                        xytext=(0, -14), ha="center", fontsize=8.5, color=color_e2e)

    ax.set_xscale("log", base=2)
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels)
    ax.minorticks_off()

    ax.set_xlabel("Input Dataset Size (Megapixels / Resolution, log₂ scale)", fontsize=10.5, labelpad=8)
    ax.set_ylabel("Speedup Relative to Single-Threaded CPU (×)", fontsize=10.5, labelpad=8)
    ax.set_title("Scalability of CUDA Histogram Implementations vs. CPU Baseline (GTX 1650)", fontsize=12, pad=12)
    ax.set_ylim(0, max_y * 1.25)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    plt.savefig(OUTPUT_IMG)
    print(f"Saved chart to: {OUTPUT_IMG} (sources: {[p.name for p in csv_files]})")

if __name__ == "__main__":
    main()