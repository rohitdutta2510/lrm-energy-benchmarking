import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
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
    "pdf.fonttype":         42,   # embed fonts — required for camera-ready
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

# Distinct tab10 colors — one unique color per model, readable in print.
# First 3 slots → DeepSeek; next 4 slots → Qwen3.
DEEPSEEK_COLORS = ["#1f77b4", "#2ca02c", "#9467bd"]           # blue, green, purple
QWEN3_COLORS    = ["#d62728", "#ff7f0e", "#8c564b", "#17becf"] # red, orange, brown, cyan

# ── Prompt styling (original plot: color = model, shape = prompt type) ────────
PROMPT_MARKERS = {
    "baseline":     "o",
    "brief":        "s",
    "eff":          "^",
    "bertsorted":   "D",
    "budget1k":     "v",
    "budget2k":     "P",
    "budget3k":     "X",
    "incontext":    "*",
    "lvlbudget":    "h",
    "shorterbetter":"p",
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

# ── By-prompt plot: color = prompt type, shape = model ───────────────────────
PROMPT_COLORS = {
    "baseline":     "#1f77b4",
    "brief":        "#ff7f0e",
    "eff":          "#2ca02c",
    "bertsorted":   "#d62728",
    "budget1k":     "#9467bd",
    "budget2k":     "#8c564b",
    "budget3k":     "#e377c2",
    "incontext":    "#7f7f7f",
    "lvlbudget":    "#bcbd22",
    "shorterbetter":"#17becf",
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

# ── Display names ─────────────────────────────────────────────────────────────
SHORT_NAMES = {
    "DeepSeek-R1-Distill-Qwen-1.5B": "DS-R1-1.5B",
    "DeepSeek-R1-Distill-Qwen-7B":   "DS-R1-7B",
    "DeepSeek-R1-Distill-Qwen-14B":  "DS-R1-14B",
    "Qwen3-0.6B": "Qwen3-0.6B",
    "Qwen3-4B":   "Qwen3-4B",
    "Qwen3-8B":   "Qwen3-8B",
    "Qwen3-14B":  "Qwen3-14B",
}

FAMILIES = [
    ("DeepSeek", DEEPSEEK_MODELS, DEEPSEEK_COLORS),
    ("Qwen3",    QWEN3_MODELS,    QWEN3_COLORS),
]


# ── Data loading ──────────────────────────────────────────────────────────────
def load_data(csv_path: Path, num_queries: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    for col in ["model", "prompt_type"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    if "acc_all" not in df.columns:
        pass_col = next((c for c in df.columns if c.startswith("pass@")), None)
        if pass_col is None:
            raise KeyError(f"CSV has neither 'acc_all' nor a 'pass@...' column. Found: {list(df.columns)}")
        df["acc_all"] = df[pass_col]
    for col in ["acc_all", "gpu_energy (Wh)"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["acc_all", "gpu_energy (Wh)"])
    df["energy_per_query"] = df["gpu_energy (Wh)"] / num_queries
    return df


# ── Core plotting ─────────────────────────────────────────────────────────────
def plot_family(ax, df, models, colors):
    model_color = {m: colors[i % len(colors)] for i, m in enumerate(models)}

    for model in models:
        mdf = df[df["model"] == model].copy()
        if mdf.empty:
            continue
        mdf = mdf.sort_values(["energy_per_query", "acc_all"])

        # Connector line: solid, thin, slightly transparent
        ax.plot(
            mdf["energy_per_query"],
            mdf["acc_all"],
            linestyle="-",
            linewidth=1.0,
            color=model_color[model],
            alpha=0.55,
            zorder=1,
        )

        for _, row in mdf.iterrows():
            ax.scatter(
                row["energy_per_query"],
                row["acc_all"],
                s=110,
                alpha=0.95,
                marker=PROMPT_MARKERS.get(row["prompt_type"], "o"),
                color=model_color[model],
                edgecolors="white",
                linewidths=1.2,
                zorder=3,
            )
            # Thin outer ring for contrast on white backgrounds
            ax.scatter(
                row["energy_per_query"],
                row["acc_all"],
                s=110,
                facecolors="none",
                edgecolors=model_color[model],
                linewidths=0.5,
                marker=PROMPT_MARKERS.get(row["prompt_type"], "o"),
                zorder=4,
            )

    return model_color


def make_family_plot(
    df: pd.DataFrame,
    family_name: str,
    models: list,
    colors: list,
    out: Path,
    dataset: str = "",
) -> None:
    # Double-column EMNLP width ≈ 6.3"; use full width for readability
    fig, ax = plt.subplots(figsize=(6.3, 3.9))

    model_color = plot_family(ax, df, models, colors)

    # ── Legends ───────────────────────────────────────────────────────────────
    model_handles = [
        Line2D(
            [0], [0],
            marker="o", linestyle="",
            color=color,
            label=SHORT_NAMES.get(model, model),
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1.0,
        )
        for model, color in zip(models, colors)
    ]

    pts_present = sorted(df[df["model"].isin(models)]["prompt_type"].unique())
    prompt_handles = [
        Line2D(
            [0], [0],
            marker=PROMPT_MARKERS.get(pt, "o"), linestyle="",
            color="#444444",
            label=PROMPT_LABELS.get(pt, pt),
            markersize=7,
        )
        for pt in pts_present
    ]

    # Prompt type legend anchored to lower-right corner
    leg_prompt = ax.legend(
        handles=prompt_handles,
        title="Prompt type",
        loc="lower right",
        handlelength=0.8,
        handleheight=0.8,
    )
    ax.add_artist(leg_prompt)

    # Measure prompt legend bbox, then place model legend to its left at the same baseline
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    prompt_bb = leg_prompt.get_window_extent(renderer=renderer)
    prompt_bb_ax = prompt_bb.transformed(ax.transAxes.inverted())

    ax.legend(
        handles=model_handles,
        title="Model",
        loc="lower right",
        bbox_to_anchor=(prompt_bb_ax.x0+0.03, prompt_bb_ax.y0-0.015),
        bbox_transform=ax.transAxes,
        handlelength=0.8,
        handleheight=0.8,
        columnspacing=0.8,
    )

    # ── Axes decoration ───────────────────────────────────────────────────────
    ax.set_xlabel("Energy per Query (Wh)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(dataset)
    ax.grid(True, which="major", linestyle="--")

    # Nudge y-axis to start at or slightly below the minimum value
    y_min = df.loc[df["model"].isin(models), "acc_all"].min()
    y_max = df.loc[df["model"].isin(models), "acc_all"].max()
    margin = (y_max - y_min) * 0.08 if y_max != y_min else 1.0
    ax.set_ylim(y_min - margin, y_max + margin)

    fig.tight_layout(pad=0.6)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved → {out}")


def make_family_plot_by_prompt(
    df: pd.DataFrame,
    family_name: str,
    models: list,
    out: Path,
    dataset: str = "",
) -> None:
    """Lines connect models within the same prompt type; color = prompt type, shape = model."""
    fig, ax = plt.subplots(figsize=(6.3, 3.9))

    for pt in sorted(df[df["model"].isin(models)]["prompt_type"].unique()):
        color = PROMPT_COLORS.get(pt, "#aaaaaa")
        pdf = df[df["model"].isin(models) & (df["prompt_type"] == pt)].copy()
        if pdf.empty:
            continue
        pdf = pdf.sort_values(["energy_per_query", "acc_all"])

        ax.plot(
            pdf["energy_per_query"],
            pdf["acc_all"],
            linestyle="-",
            linewidth=1.0,
            color=color,
            alpha=0.55,
            zorder=1,
        )

        for _, row in pdf.iterrows():
            marker = MODEL_MARKERS.get(row["model"], "o")
            ax.scatter(
                row["energy_per_query"],
                row["acc_all"],
                s=110,
                alpha=0.95,
                marker=marker,
                color=color,
                edgecolors="white",
                linewidths=1.2,
                zorder=3,
            )
            ax.scatter(
                row["energy_per_query"],
                row["acc_all"],
                s=110,
                facecolors="none",
                edgecolors=color,
                linewidths=0.5,
                marker=marker,
                zorder=4,
            )

    # ── Legends ───────────────────────────────────────────────────────────────
    pts_present = sorted(df[df["model"].isin(models)]["prompt_type"].unique())
    prompt_handles = [
        Line2D(
            [0], [0],
            color=PROMPT_COLORS.get(pt, "#aaaaaa"), linestyle="-", linewidth=2,
            label=PROMPT_LABELS.get(pt, pt),
        )
        for pt in pts_present
    ]

    model_handles = [
        Line2D(
            [0], [0],
            marker=MODEL_MARKERS.get(m, "o"), linestyle="",
            color="#444444",
            label=SHORT_NAMES.get(m, m),
            markersize=7,
        )
        for m in models
    ]

    leg_prompt = ax.legend(
        handles=prompt_handles,
        title="Prompt type",
        loc="lower right",
        handlelength=1.2,
        handleheight=0.8,
    )
    ax.add_artist(leg_prompt)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    prompt_bb = leg_prompt.get_window_extent(renderer=renderer)
    prompt_bb_ax = prompt_bb.transformed(ax.transAxes.inverted())

    ax.legend(
        handles=model_handles,
        title="Model",
        loc="lower right",
        bbox_to_anchor=(prompt_bb_ax.x0+0.03, prompt_bb_ax.y0-0.015),
        bbox_transform=ax.transAxes,
        handlelength=0.8,
        handleheight=0.8,
        columnspacing=0.8,
    )

    # ── Axes decoration ───────────────────────────────────────────────────────
    ax.set_xlabel("Energy per Query (Wh)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(dataset)
    ax.grid(True, which="major", linestyle="--")

    y_min = df.loc[df["model"].isin(models), "acc_all"].min()
    y_max = df.loc[df["model"].isin(models), "acc_all"].max()
    margin = (y_max - y_min) * 0.08 if y_max != y_min else 1.0
    ax.set_ylim(y_min - margin, y_max + margin)

    fig.tight_layout(pad=0.6)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"Saved → {out}")


# ── Entry point ───────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot energy per query vs accuracy for DeepSeek and Qwen3 families"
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
        "--style",
        choices=["by-model", "by-prompt"],
        default="by-model",
        help="by-model: color=model, shape=prompt  |  by-prompt: color=prompt, shape=model",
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

    for family_name, models, colors in FAMILIES:
        suffix = f"energy_per_query_vs_accuracy_{family_name.lower()}"
        if args.style == "by-prompt":
            out = args.outdir / f"{suffix}_by_prompt.pdf"
            make_family_plot_by_prompt(df, family_name, models, out, dataset=args.dataset)
        else:
            out = args.outdir / f"{suffix}.pdf"
            make_family_plot(df, family_name, models, colors, out, dataset=args.dataset)


if __name__ == "__main__":
    main()
