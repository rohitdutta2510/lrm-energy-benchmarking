import argparse
import json
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from transformers import AutoTokenizer


if not os.environ.get("DISPLAY"):
    import matplotlib

    matplotlib.use("Agg")


MODEL_MAP = {
    "Qwen3-0.6B": "Qwen/Qwen3-0.6B",
    "Qwen3-4B": "Qwen/Qwen3-4B",
    "Qwen3-8B": "Qwen/Qwen3-8B",
    "Qwen3-14B": "Qwen/Qwen3-14B",
    "Qwen3-4B-Thinking-2507": "Qwen/Qwen3-4B-Thinking-2507",
    "gpt-oss-20b-low": "openai/gpt-oss-20b",
    "gpt-oss-20b-medium": "openai/gpt-oss-20b",
    "gpt-oss-20b-high": "openai/gpt-oss-20b",
    "Llama-3.1-8B-Instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "Llama-3.2-3B-Instruct": "meta-llama/Llama-3.2-3B-Instruct",
    "gemma-3-4b-it": "google/gemma-3-4b-it",
    "gemma-3-12b-it": "google/gemma-3-12b-it",
    "DeepSeek-R1-Distill-Qwen-1.5B": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "DeepSeek-R1-Distill-Qwen-7B": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "DeepSeek-R1-Distill-Qwen-14B": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
}


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Plot batch token count vs energy for exp_1 run directories."
    )
    parser.add_argument(
        "--exp_dir",
        type=Path,
        default=repo_root / "temp_outs" / "temp_outs_all_40k_batch" / "bs_16" / "exp_1",
        help="Directory containing experiment subdirectories.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=repo_root / "performance" / "token_vs_energy_new" / "bs_16", 
        help="Directory where plots and summaries will be written.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional dataset prefix to filter directories, e.g. aime25 or math500.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model name to filter directories, e.g. DeepSeek-R1-Distill-Qwen-1.5B.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display plots interactively when a GUI is available.",
    )
    return parser.parse_args()


def extract_gpu_energy_uj(energy_value) -> float:
    if pd.isna(energy_value):
        raise ValueError("Missing energy value")

    if isinstance(energy_value, (int, float, np.integer, np.floating)):
        return float(energy_value)

    text = str(energy_value)
    match = re.search(r"gpu_energy=\{0:\s*([0-9.]+)\}", text)
    if match:
        return float(match.group(1))

    match = re.search(r"([0-9.]+)", text)
    if match:
        return float(match.group(1))

    raise ValueError(f"Could not parse energy value: {energy_value!r}")


def energy_to_wh(energy_raw: float) -> float:
    return (energy_raw * 0.2777777) / 1000.0


def count_tokens(tokenizer: AutoTokenizer, text: str) -> int:
    return len(tokenizer.encode(text))


def load_generations(output_path: Path) -> list[str]:
    with output_path.open() as fp:
        payload = json.load(fp)

    if not payload or not isinstance(payload, list):
        raise ValueError(f"Unexpected output format in {output_path}")

    generations = payload[0]
    if not isinstance(generations, list):
        raise ValueError(f"Unexpected generations format in {output_path}")

    return generations


def reconstruct_batches(
    generations: list[str],
    batch_df: pd.DataFrame,
    tokenizer: AutoTokenizer,
) -> pd.DataFrame:
    batch_df = batch_df.copy()
    batch_df["batch_size"] = batch_df["batch_size"].astype(int)

    token_rows = []
    start_idx = 0

    for row in batch_df.itertuples(index=False):
        batch_size = int(row.batch_size)
        end_idx = start_idx + batch_size
        batch_outputs = generations[start_idx:end_idx]

        if len(batch_outputs) != batch_size:
            raise ValueError(
                f"Batch size mismatch for batch_idx={row.batch_idx}: "
                f"expected {batch_size}, found {len(batch_outputs)}"
            )

        token_counts = [count_tokens(tokenizer, output) for output in batch_outputs]
        total_tokens = int(sum(token_counts))

        energy_raw = extract_gpu_energy_uj(row.energy)
        energy_wh = energy_to_wh(energy_raw)

        token_rows.append(
            {
                "batch_idx": int(row.batch_idx),
                "batch_size": batch_size,
                "token_count": total_tokens,
                "avg_tokens_per_sample": total_tokens / batch_size if batch_size else 0.0,
                "gpu_energy_raw": energy_raw,
                "gpu_energy_wh": energy_wh,
                "elapsed_time": float(row.energy.split("time=")[1].split(",")[0]) if isinstance(row.energy, str) and "time=" in row.energy else np.nan,
            }
        )

        start_idx = end_idx

    expected_consumed = int(batch_df["batch_size"].sum())
    if start_idx != expected_consumed:
        raise ValueError(
            f"Batch reconstruction mismatch: consumed {start_idx}, expected {expected_consumed}"
        )

    if expected_consumed > len(generations):
        raise ValueError(
            f"Not enough generations to satisfy batches: need {expected_consumed}, got {len(generations)}"
        )

    return pd.DataFrame(token_rows)


def drop_last_partial_batch(batch_df: pd.DataFrame) -> pd.DataFrame:
    if len(batch_df) >= 2 and batch_df.iloc[-1]["batch_size"] < batch_df["batch_size"].iloc[:-1].max():
        return batch_df.iloc[:-1].copy()

    return batch_df


def parse_directory_name(dir_name: str) -> tuple[str, str, str]:
    dataset_prompt, modelname = dir_name.rsplit("_", 1)
    dataset, prompt_type = dataset_prompt.split("-", 1)
    return dataset, prompt_type, modelname


def plot_batch_energy(df: pd.DataFrame, title: str, output_path: Path, show: bool) -> None:
    sns.set_theme(style="darkgrid")
    plt.figure(figsize=(10, 7))

    ax = sns.scatterplot(
        data=df,
        x="token_count",
        y="gpu_energy_wh",
        hue="batch_size",
        palette="viridis",
        s=90,
        edgecolor="black",
    )

    if len(df) >= 2:
        sns.regplot(
            data=df,
            x="token_count",
            y="gpu_energy_wh",
            scatter=False,
            ax=ax,
            color="#d62728",
            line_kws={"linewidth": 2},
        )

    corr = df["token_count"].corr(df["gpu_energy_wh"])
    if pd.notna(corr):
        ax.text(
            0.03,
            0.97,
            f"Pearson r = {corr:.4f}",
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85},
        )

    ax.set_title(title)
    ax.set_xlabel("Tokens produced in batch")
    ax.set_ylabel("GPU energy (Wh)")
    ax.legend(title="batch_size", loc="lower right")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    if show and os.environ.get("DISPLAY"):
        plt.show()

    plt.close()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    for dir_path in sorted(p for p in args.exp_dir.iterdir() if p.is_dir()):
        try:
            dataset, prompt_type, modelname = parse_directory_name(dir_path.name)
        except ValueError:
            continue

        if args.dataset is not None and dataset != args.dataset:
            continue
        if args.model is not None and modelname != args.model:
            continue

        output_path = dir_path / "output_vllm.json"
        batch_energy_path = dir_path / "batch_energy.csv"

        if not output_path.exists() or not batch_energy_path.exists():
            continue

        if modelname not in MODEL_MAP:
            print(f"Skipping {dir_path.name}: model '{modelname}' is not in MODEL_MAP")
            continue

        tokenizer = AutoTokenizer.from_pretrained(MODEL_MAP[modelname])
        generations = load_generations(output_path)
        batch_df = pd.read_csv(batch_energy_path)
        batch_df.columns = [column.strip() for column in batch_df.columns]

        full_df = reconstruct_batches(generations, batch_df, tokenizer)
        full_df.insert(0, "dataset", dataset)
        full_df.insert(1, "prompt_type", prompt_type)
        full_df.insert(2, "model", modelname)

        summary_rows.append(full_df)

        csv_out = args.out_dir / f"{dir_path.name}_batch_token_energy.csv"
        full_df.to_csv(csv_out, index=False)

        plot_df = drop_last_partial_batch(full_df)

        plot_out = args.out_dir / f"{dir_path.name}_token_vs_energy.png"
        plot_title = f"Token vs Energy - {dataset}-{prompt_type} - {modelname}"
        plot_batch_energy(plot_df, plot_title, plot_out, args.show)

        print(f"Saved {plot_out}")
        print(f"Saved {csv_out}")

    if summary_rows:
        combined = pd.concat(summary_rows, ignore_index=True)
        combined.to_csv(args.out_dir / "all_batch_token_energy.csv", index=False)
        print(f"Saved {args.out_dir / 'all_batch_token_energy.csv'}")


if __name__ == "__main__":
    main()