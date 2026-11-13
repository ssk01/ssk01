"""Optional report plotter: python3 plot_results.py (requires matplotlib)."""
import csv
import os
from pathlib import Path
import statistics
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "cache-eviction-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
rows = list(csv.DictReader((root / "results/capacity-sweep.csv").open()))
policies = ["lru", "inactive_active", "mglru_sim", "mglru_fg_sim"]
labels = ["LRU", "Inactive / active", "MGLRU-sim", "MGLRU-FG-sim"]
colors = ["#475569", "#2563eb", "#d97706", "#9333ea"]
markers = ["o", "s", "^", "D"]
capacities = sorted({int(r["capacity"]) for r in rows})
fig, axes = plt.subplots(2, 2, figsize=(11, 7.7))
for ax, workload, title, hot_only in zip(
    axes.flat,
    ["one_hit", "two_hit", "phase_slow", "zipf_0.9"],
    ["One-hit cold traffic: protecting durable hot keys",
     "Two-hit cold traffic: false promotion",
     "Slow phase switch: adaptation cost",
     "Stationary Zipf 0.9: frequency benefit"],
    [True, True, False, False],
):
    for policy, label, color, marker in zip(policies, labels, colors, markers):
        values = []
        for cap in capacities:
            samples = [r for r in rows if r["workload"] == workload
                       and r["policy"] == policy and int(r["capacity"]) == cap]
            values.append(statistics.mean(
                100 * int(r["hot_hits"]) / int(r["hot_requests"]) if hot_only
                else 100 * int(r["misses"]) / int(r["requests"]) for r in samples))
        ax.plot(capacities, values, label=label, color=color, marker=marker,
                linewidth=2, markersize=5, alpha=0.9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(capacities, [str(c) for c in capacities])
    ax.set_xlabel("Cache capacity (entries)")
    ax.set_ylabel("Hot-request hit rate (%) - higher is better" if hot_only
                  else "Overall miss rate (%) - lower is better")
    ax.set_ylim(-2, 104 if hot_only else 75)
    ax.set_title(title, fontsize=11, loc="left", pad=10)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Same request trace, different cache capacity", fontsize=17, x=0.07, ha="left")
handles, names = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=4, frameon=False)
fig.text(0.07, 0.015, "5 seeds; 400,000 measured requests/seed; fixed hot sets and phase lengths.\n"
         "Single-thread teaching models. Upper panels isolate hot requests (10% of traffic).", fontsize=9, color="#475569")
fig.tight_layout(rect=(0.02, 0.06, 0.99, 0.88), h_pad=2.3)
fig.savefig(root / "results/capacity-sweep.png", dpi=170)
print("Wrote results/capacity-sweep.png")
