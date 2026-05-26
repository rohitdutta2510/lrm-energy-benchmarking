import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
from matplotlib.lines import Line2D

# ── Publication-quality rcParams (EMNLP double-column) ────────────────────────
mpl.rcParams.update({
    "font.family":          "serif",
    "font.serif":           ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size":            11,
    "axes.labelsize":       12,
    "axes.titlesize":       12,
    "axes.titlepad":        8,
    "axes.labelpad":        6,
    "axes.linewidth":       0.8,
    "axes.spines.top":      True,
    "axes.spines.right":    True,
    "xtick.labelsize":      10,
    "ytick.labelsize":      10,
    "xtick.major.width":    0.8,
    "ytick.major.width":    0.8,
    "xtick.major.size":     4,
    "ytick.major.size":     4,
    "xtick.direction":      "out",
    "ytick.direction":      "out",
    "legend.fontsize":      9,
    "legend.title_fontsize": 10,
    "legend.framealpha":    0.92,
    "legend.edgecolor":     "0.75",
    "legend.borderpad":     0.5,
    "legend.handletextpad": 0.4,
    "grid.linewidth":       0.5,
    "grid.alpha":           0.35,
    "grid.color":           "#AAAAAA",
    "lines.linewidth":      1.5,
    "figure.dpi":           150,
    "savefig.dpi":          300,
    "pdf.fonttype":         42,
    "ps.fonttype":          42,
})

# ── Model families ────────────────────────────────────────────────────────────
DEEPSEEK_MODELS = [
    "DeepSeek-R1-Distill-Qwen-1.5B",
    "DeepSeek-R1-Distill-Qwen-7B",
    "DeepSeek-R1-Distill-Qwen-14B",
]

QWEN3_MODELS = [
    "Qwen3-0.6B",
    "Qwen3-4B",
    "Qwen3-8B",
    "Qwen3-14B",
]

# Model size in billions of parameters
MODEL_SIZES = {
    "DeepSeek-R1-Distill-Qwen-1.5B": 1.5,
    "DeepSeek-R1-Distill-Qwen-7B":   7.0,
    "DeepSeek-R1-Distill-Qwen-14B":  14.0,
    "Qwen3-0.6B": 0.6,
    "Qwen3-4B":   4.0,
    "Qwen3-8B":   8.0,
    "Qwen3-14B":  14.0,
}

# Display names
SHORT_NAMES = {
    "DeepSeek-R1-Distill-Qwen-1.5B": "DS-R1-1.5B",
    "DeepSeek-R1-Distill-Qwen-7B":   "DS-R1-7B",
    "DeepSeek-R1-Distill-Qwen-14B":  "DS-R1-14B",
    "Qwen3-0.6B": "Qwen3-0.6B",
    "Qwen3-4B":   "Qwen3-4B",
    "Qwen3-8B":   "Qwen3-8B",
    "Qwen3-14B":  "Qwen3-14B",
}

# ── Prompt type styling: color = prompt type, shape = model ──────────────────
PROMPT_COLORS = {
    "baseline":     "#1f77b4",
    "brief":        "#ff7f0e",
    "eff":          "#2ca02c",
    "bertsorted":   "#d62728",
    "budget0.5k":   "#aec7e8",
    "budget1k":     "#9467bd",
    "budget1.5k":   "#ffbb78",
    "budget2k":     "#8c564b",
    "budget3k":     "#e377c2",
    "budget4k":     "#98df8a",
    "budget5k":     "#ff9896",
    "budget6k":     "#c5b0d5",
    "budget8k":     "#c49c94",
    "budget9k":     "#f7b6d2",
    "incontext":    "#7f7f7f",
    "lvlbudget":    "#bcbd22",
    "shorterbetter":"#17becf",
}
PROMPT_LABELS  = {
    "baseline":     "Baseline",
    "brief":        "Brief",
    "eff":          "Efficient",
    "bertsorted":   "Tok-Aware",
    "budget0.5k":     "Budget-0.5k",
    "budget1k":     "Budget-1k",
    "budget1.5k":     "Budget-1.5k",
    "budget2k":     "Budget-2k",
    "budget3k":     "Budget-3k",
    "budget4k":     "Budget-4k",
    "budget5k":     "Budget-5k",
    "budget6k":     "Budget-6k",
    "budget8k":     "Budget-8k",
    "budget9k":     "Budget-9k",
    "incontext":    "In-Context",
    "lvlbudget":    "Level-Budget",
    "shorterbetter":"ShorterBetter",
}

MODEL_MARKERS = {
    "DeepSeek-R1-Distill-Qwen-1.5B": "o",
    "DeepSeek-R1-Distill-Qwen-7B":   "s",
    "DeepSeek-R1-Distill-Qwen-14B":  "^",
    "Qwen3-0.6B": "D",
    "Qwen3-4B":   "v",
    "Qwen3-8B":   "P",
    "Qwen3-14B":  "X",
}

FAMILIES = [
    ("DeepSeek", DEEPSEEK_MODELS),
    ("Qwen3",    QWEN3_MODELS),
]


# ── Data loading ──────────────────────────────────────────────────────────────
def load_data(csv_path: Path, num_queries: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    for col in ["model", "prompt_type"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    df["gpu_energy (Wh)"] = pd.to_numeric(df["gpu_energy (Wh)"], errors="coerce")
    df = df.dropna(subset=["gpu_energy (Wh)"])
    df["energy_per_query"] = df["gpu_energy (Wh)"] / num_queries
    df["model_size_b"] = df["model"].map(MODEL_SIZES)
    df = df.dropna(subset=["model_size_b"])
    return df


# ── Core plotting ─────────────────────────────────────────────────────────────
def _plot_size_vs_y(
    ax,
    family_df: pd.DataFrame,
    models: list,
    y_col: str,
    log_x: bool,
) -> None:
    """Shared scatter/line drawing: x = model size, y = y_col, color = prompt type."""
    for pt in sorted(family_df["prompt_type"].unique()):
        color = PROMPT_COLORS.get(pt, "#aaaaaa")
        pdf = family_df[family_df["prompt_type"] == pt].copy()
        if pdf.empty:
            continue
        pdf = pdf.sort_values("model_size_b")

        ax.plot(
            pdf["model_size_b"],
            pdf[y_col],
            linestyle="-",
            linewidth=1.4,
            color=color,
            alpha=0.6,
            zorder=1,
        )

        for _, row in pdf.iterrows():
            marker = MODEL_MARKERS.get(row["model"], "o")
            ax.scatter(
                row["model_size_b"], row[y_col],
                s=110, alpha=0.95, marker=marker,
                color=color, edgecolors="white", linewidths=1.2, zorder=3,
            )
            ax.scatter(
                row["model_size_b"], row[y_col],
                s=110, facecolors="none", edgecolors=color,
                linewidths=0.5, marker=marker, zorder=4,
            )


def _add_legends(fig, ax, models, family_df):
    """Stack prompt-type legend above model legend, both anchored upper-left."""
    prompt_handles = [
        Line2D([0], [0], color=PROMPT_COLORS.get(pt, "#aaaaaa"), linestyle="-", linewidth=2,
               label=PROMPT_LABELS.get(pt, pt))
        for pt in sorted(family_df["prompt_type"].unique())
    ]
    model_handles = [
        Line2D([0], [0], marker=MODEL_MARKERS.get(m, "o"), linestyle="",
               color="#444444", label=SHORT_NAMES.get(m, m), markersize=7)
        for m in models if m in family_df["model"].values
    ]

    leg_prompt = ax.legend(
        handles=prompt_handles, title="Prompt type", loc="upper left",
        handlelength=1.2, handleheight=0.8,
    )
    ax.add_artist(leg_prompt)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    prompt_bb = leg_prompt.get_window_extent(renderer=renderer)
    prompt_bb_ax = prompt_bb.transformed(ax.transAxes.inverted())

    ax.legend(
        handles=model_handles, title="Model", loc="upper left",
        bbox_to_anchor=(prompt_bb_ax.x1-0.03, prompt_bb_ax.y1+0.015),
        bbox_transform=ax.transAxes,
        handlelength=0.8, handleheight=0.8, columnspacing=0.8,
    )


def _decorate_x_axis(ax, family_df, log_x):
    sizes = sorted(family_df["model_size_b"].unique())
    if log_x:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.set_xticks(sizes)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}B"))


def make_size_vs_energy_plot(
    df: pd.DataFrame,
    family_name: str,
    models: list,
    out: Path,
    log_x: bool = False,
    dataset: str = "",
) -> None:
    """One line per prompt type; x = model size (B), y = energy per query (Wh)."""
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    family_df = df[df["model"].isin(models)]

    _plot_size_vs_y(ax, family_df, models, "energy_per_query", log_x)
    _add_legends(fig, ax, models, family_df)
    _decorate_x_axis(ax, family_df, log_x)

    ax.set_xlabel("Model Size (B parameters)")
    ax.set_ylabel("Energy per Query (Wh)")
    ax.set_title(dataset)
    ax.grid(True, which="major", linestyle="--")

    y_vals = family_df["energy_per_query"]
    y_min, y_max = y_vals.min(), y_vals.max()
    margin = (y_max - y_min) * 0.08 if y_max != y_min else 1e-6
    ax.set_ylim(max(0, y_min - margin), y_max + margin)

    fig.tight_layout(pad=0.6)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved → {out}")


def make_size_vs_total_energy_plot(
    df: pd.DataFrame,
    family_name: str,
    models: list,
    out: Path,
    log_x: bool = False,
    dataset: str = "",
) -> None:
    """One line per prompt type; x = model size (B), y = total GPU energy (Wh)."""
    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    family_df = df[df["model"].isin(models)]

    _plot_size_vs_y(ax, family_df, models, "gpu_energy (Wh)", log_x)
    _add_legends(fig, ax, models, family_df)
    _decorate_x_axis(ax, family_df, log_x)

    ax.set_xlabel("Model Size (B Parameters)")
    ax.set_ylabel("Total GPU Energy (Wh)")
    ax.set_title(dataset)
    ax.grid(True, which="major", linestyle="--")

    y_vals = family_df["gpu_energy (Wh)"]
    y_min, y_max = y_vals.min(), y_vals.max()
    margin = (y_max - y_min) * 0.08 if y_max != y_min else 1e-6
    ax.set_ylim(max(0, y_min - margin), y_max + margin)

    fig.tight_layout(pad=0.6)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved → {out}")


# ── Entry point ───────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot model size vs energy per query for DeepSeek and Qwen3 families"
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("../../performance/performance_all_40k/average_math500.csv"),
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("../../performance/performance_all_40k/plots"),
    )
    parser.add_argument(
        "--num-queries",
        type=int,
        required=True,
        help="Number of queries used to normalise GPU energy (e.g. 500 for MATH-500)",
    )
    parser.add_argument(
        "--log-x",
        action="store_true",
        help="Use log scale on the model-size axis",
    )
    parser.add_argument(
        "--plot",
        choices=["per-query", "total", "both"],
        default="both",
        help="Which energy metric to plot (default: both)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="",
        help="Dataset name to include in the plot title (e.g. MATH-500)",
    )
    args = parser.parse_args()

    df = load_data(args.csv, args.num_queries)
    df = df[df["model"].isin(DEEPSEEK_MODELS + QWEN3_MODELS)]

    for family_name, models in FAMILIES:
        fn = family_name.lower()
        if args.plot in ("per-query", "both"):
            make_size_vs_energy_plot(
                df, family_name, models,
                args.outdir / f"size_vs_energy_per_query_{fn}.pdf",
                log_x=args.log_x,
                dataset=args.dataset,
            )
        if args.plot in ("total", "both"):
            make_size_vs_total_energy_plot(
                df, family_name, models,
                args.outdir / f"size_vs_total_energy_{fn}.pdf",
                log_x=args.log_x,
                dataset=args.dataset,
            )


if __name__ == "__main__":
    main()
