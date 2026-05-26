import os
import json
import glob
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from argparse import ArgumentParser


DATASETS = ["gsm8k", "aime25", "gpqaDiamond", "humaneval"]


def argparse():
    parser = ArgumentParser(description="Plot difficulty scatter plots for multiple datasets.")
    parser.add_argument("--annotated_dir", type=str, default="../../datasets/Annotated_Difficulty",
                        help="Directory containing annotated difficulty CSVs")
    parser.add_argument("--perf_dir", type=str, default="../../performance/performance_all_40k",
                        help="Performance directory containing exp_N subdirectories with labels/ and token_counts/")
    parser.add_argument("--res_dir", type=str, default="../../temp_outs/temp_outs_all_40k",
                        help="Temp outputs directory (used for humaneval per-question labels)")
    parser.add_argument("--datasets", nargs="+", default=DATASETS,
                        choices=DATASETS, help="Datasets to plot")
    parser.add_argument("--exp", type=str, default=None,
                        help="Specific experiment directory name (e.g. exp_1). Defaults to all exp_* dirs.")
    return parser.parse_args()


def plot_difficulty_scatter(count_tot, labels, levels, modelname, output_path):
    """Plot scatter of token count vs difficulty level (correct vs incorrect)."""
    completed_levels = [levels[i] for i, l in enumerate(labels) if l != -1]
    completed_labels = [l for l in labels if l != -1]

    if len(completed_labels) == 0 or len(count_tot) == 0:
        print(f"  Skipping {output_path}: no completed answers")
        return

    plot_df = pd.DataFrame({
        "count_tot": count_tot,
        "level": completed_levels,
        "label": completed_labels
    })

    COLOR_CORRECT   = "#2166AC"
    COLOR_INCORRECT = "#D6604D"
    color_map   = {0: COLOR_INCORRECT, 1: COLOR_CORRECT}
    label_names = {0: "Incorrect",     1: "Correct"}

    mean_correct   = plot_df[plot_df["label"] == 1].groupby("level")["count_tot"].mean()
    mean_incorrect = plot_df[plot_df["label"] == 0].groupby("level")["count_tot"].mean()

    sns.set_theme(style="ticks", font="serif", font_scale=1.0)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))

    np.random.seed(42)
    jitter = np.random.uniform(-0.18, 0.18, len(plot_df))
    for label_val in [0, 1]:
        mask = plot_df["label"] == label_val
        ax.scatter(
            plot_df.loc[mask, "level"] + jitter[mask],
            plot_df.loc[mask, "count_tot"],
            s=22, alpha=0.35, c=color_map[label_val],
            linewidths=0, label=label_names[label_val], zorder=2
        )

    if len(mean_correct) > 1:
        ax.plot(mean_correct.index, mean_correct.values,
                color=COLOR_CORRECT, linewidth=2.0, zorder=4)
    if len(mean_incorrect) > 1:
        ax.plot(mean_incorrect.index, mean_incorrect.values,
                color=COLOR_INCORRECT, linewidth=2.0, zorder=4)

    ax.scatter(mean_correct.index, mean_correct.values,
               s=110, c=COLOR_CORRECT, edgecolors="white", linewidths=1.5,
               marker="D", zorder=5, label="Mean (Correct)")
    ax.scatter(mean_incorrect.index, mean_incorrect.values,
               s=110, c=COLOR_INCORRECT, edgecolors="white", linewidths=1.5,
               marker="D", zorder=5, label="Mean (Incorrect)")

    ax.set_title(modelname, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel("Difficulty Level", fontsize=11)
    ax.set_ylabel("Total Tokens", fontsize=11)

    all_levels = sorted(plot_df["level"].unique())
    ax.set_xticks(all_levels)
    ax.tick_params(axis="both", labelsize=10)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v / 1000)}K"))
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color="#DDDDDD")
    ax.set_axisbelow(True)

    ax.legend(
        loc="upper left", fontsize=9.5,
        framealpha=0.92, edgecolor="#CCCCCC",
        borderpad=0.5, handletextpad=0.4
    )

    sns.despine()
    plt.tight_layout(pad=0.5)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def load_humaneval_labels(results_jsonl_path, annotated_df):
    """Derive per-question pass/fail labels from humaneval results jsonl, aligned to annotated_df order."""
    results = {}
    with open(results_jsonl_path) as f:
        for line in f:
            r = json.loads(line)
            results[r["task_id"]] = int(r["passed"])
    return [results.get(tid, -1) for tid in annotated_df["task_id"]]


def parse_stem(filename, dataset):
    """Parse '{dataset}-{prompt_type}_{modelname}.json' -> (prompt_type, modelname)."""
    stem = filename[len(dataset) + 1:-5]  # strip 'dataset-' prefix and '.json'
    idx = stem.index("_")
    return stem[:idx], stem[idx + 1:]


def main():
    args = argparse()

    exp_dirs = sorted(glob.glob(os.path.join(args.perf_dir, "exp_*")))
    if args.exp:
        exp_dirs = [os.path.join(args.perf_dir, args.exp)]

    for exp_dir in exp_dirs:
        exp_name = os.path.basename(exp_dir)
        plot_dir = os.path.join(exp_dir, "plots", "diffculty")
        os.makedirs(plot_dir, exist_ok=True)

        token_count_dir = os.path.join(exp_dir, "token_counts")
        label_dir = os.path.join(exp_dir, "labels")

        for dataset in args.datasets:
            annotated_path = os.path.join(args.annotated_dir, f"{dataset}-baseline-annotated.csv")
            if not os.path.exists(annotated_path):
                print(f"Annotated CSV not found, skipping {dataset}: {annotated_path}")
                continue

            annotated_df = pd.read_csv(annotated_path)
            levels = annotated_df["level"].tolist()

            tok_files = sorted(glob.glob(os.path.join(token_count_dir, f"{dataset}-*_*.json")))
            if not tok_files:
                print(f"No token count files found for {dataset} in {exp_name}")
                continue

            for tok_path in tok_files:
                filename = os.path.basename(tok_path)
                prompt_type, modelname = parse_stem(filename, dataset)

                with open(tok_path) as f:
                    count_tot = json.load(f)["count_tot"]

                if dataset == "humaneval":
                    res_subdir = os.path.join(args.res_dir, exp_name,
                                              f"{dataset}-{prompt_type}_{modelname}")
                    results_file = os.path.join(res_subdir, "extracted_codes.jsonl_results.jsonl")
                    if not os.path.exists(results_file):
                        print(f"  Humaneval results not found, skipping: {results_file}")
                        continue
                    labels = load_humaneval_labels(results_file, annotated_df)
                else:
                    lab_path = os.path.join(label_dir, filename)
                    if not os.path.exists(lab_path):
                        print(f"  Labels file not found, skipping: {lab_path}")
                        continue
                    with open(lab_path) as f:
                        labels = json.load(f)["labels"]

                output_path = os.path.join(
                    plot_dir, f"{dataset}-{prompt_type}_{modelname}_output.png"
                )
                print(f"Plotting [{exp_name}] {dataset}-{prompt_type} / {modelname}")
                plot_difficulty_scatter(count_tot, labels, levels, modelname, output_path)


if __name__ == "__main__":
    main()
