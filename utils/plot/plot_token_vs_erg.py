import argparse
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

# EMNLP / ACL: serif font matching Times New Roman, all sizes scaled to figure
mpl.rcParams.update({
	"font.family": "serif",
	"font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
	"font.size": 10,
	"axes.labelsize": 12,
	"axes.titlesize": 11,
	"xtick.labelsize": 10,
	"ytick.labelsize": 10,
	"legend.fontsize": 9,
	"legend.title_fontsize": 10,
	"axes.linewidth": 0.8,
	"xtick.major.width": 0.8,
	"ytick.major.width": 0.8,
	"lines.linewidth": 1.0,
	"patch.linewidth": 0.8,
})


def _shorten(name: str) -> str:
    name = re.sub(r"(?i)DeepSeek-R1-Distill-Qwen-", "DS-R1-", name)
    name = re.sub(r"(?i)DeepSeek-", "DS-", name)
    name = re.sub(r"(?i)Qwen3-", "Qw3-", name)
    name = re.sub(r"(?i)-Instruct", "", name)
    return name


def load_data(csv_path: Path) -> pd.DataFrame:
	df = pd.read_csv(csv_path, skipinitialspace=True)
	df.columns = [c.strip() for c in df.columns]

	for col in ["model", "prompt_type"]:
		if col in df.columns:
			df[col] = df[col].astype(str).str.strip()

	df["avg_total_op"] = pd.to_numeric(df["avg_total_op"], errors="coerce")
	df["gpu_energy (Wh)"] = pd.to_numeric(df["gpu_energy (Wh)"], errors="coerce")
	return df.dropna(subset=["avg_total_op", "gpu_energy (Wh)"])


def plot_scatter(df: pd.DataFrame, output_path: Path) -> None:
	# Full text-width figure for EMNLP (6.97" wide)
	_, ax = plt.subplots(figsize=(6.5, 4.0), constrained_layout=True)

	# Per-model label nudges (dx, dy) in points. Key is the short name from _shorten().
	# Add entries here to move individual labels away from their default position.
	label_offsets: dict[str, tuple[float, float]] = {
		"DS-R1-1.5B": (-32, 10),
		"Qw3-0.6B": (-33, 10),
		"Qw3-4B": (5, 5),
	}

	marker_pool = ["o", "s", "^", "D", "P", "X", "v", "<", ">", "*"]
	color_pool = plt.get_cmap("tab10")
	models = list(dict.fromkeys(df["model"])) if "model" in df.columns else []
	model_to_color = {model: color_pool(i % 10) for i, model in enumerate(models)}

	if "prompt_type" in df.columns:
		prompt_types = sorted(df["prompt_type"].unique())
		prompt_to_marker = {
			pt: marker_pool[i % len(marker_pool)]
			for i, pt in enumerate(prompt_types)
		}
		known_order = ["baseline", "brief", "eff", 
				#  "budget1k", "budget2k", "budget3k"
				 ]
		rank, prompt_order = 0, {}
		for pt in known_order:
			if pt in prompt_types:
				prompt_order[pt] = rank
				rank += 1
		for pt in sorted(prompt_types):
			if pt not in prompt_order:
				prompt_order[pt] = rank
				rank += 1

		for model, group in df.groupby("model"):
			group = group.copy()
			group["prompt_rank"] = group["prompt_type"].map(prompt_order).fillna(999)
			group = group.sort_values("avg_total_op")
			ax.plot(
				group["avg_total_op"],
				group["gpu_energy (Wh)"],
				linestyle=":",
				linewidth=1.0,
				color=model_to_color.get(model, "0.35"),
				alpha=0.75,
				zorder=1,
			)

		for _, row in df.iterrows():
			ax.scatter(
				row["avg_total_op"],
				row["gpu_energy (Wh)"],
				s=100,
				alpha=0.9,
				marker=prompt_to_marker.get(row["prompt_type"], "o"),
				color=model_to_color.get(row["model"]),
				edgecolors=model_to_color.get(row["model"]),
				linewidths=0.6,
				zorder=2,
			)

		prompt_handles = [
			Line2D([0], [0], marker=prompt_to_marker[pt], linestyle="", color="black",
				   label=pt, markersize=6)
			for pt in prompt_types
		]

		ax.legend(
			handles=prompt_handles,
			title="Prompt Type",
			loc="lower right",
			framealpha=0.9,
			fontsize=10,
			title_fontsize=10,
			handlelength=1.2,
			borderpad=0.5,
		)

		for model, group in df.groupby("model"):
			last = group.loc[group["avg_total_op"].idxmax()]
			short = _shorten(model)
			dx, dy = label_offsets.get(short, (6, 0))
			ax.annotate(
				short,
				xy=(last["avg_total_op"], last["gpu_energy (Wh)"]),
				xytext=(dx, dy),
				textcoords="offset points",
				fontsize=10,
				ha="left",
				va="center",
				color="black",
			)
	else:
		for model, group in df.groupby("model"):
			group = group.sort_values("avg_total_op")
			ax.plot(
				group["avg_total_op"],
				group["gpu_energy (Wh)"],
				linestyle=":",
				linewidth=1.0,
				color=model_to_color.get(model, "0.35"),
				alpha=0.75,
				zorder=1,
			)

		for _, row in df.iterrows():
			ax.scatter(
				row["avg_total_op"],
				row["gpu_energy (Wh)"],
				s=100,
				alpha=0.9,
				marker="o",
				color=model_to_color.get(row["model"]),
				edgecolors=model_to_color.get(row["model"]),
				linewidths=0.6,
				zorder=2,
			)

		for model, group in df.groupby("model"):
			last = group.loc[group["avg_total_op"].idxmax()]
			short = _shorten(model)
			dx, dy = label_offsets.get(short, (6, 0))
			ax.annotate(
				short,
				xy=(last["avg_total_op"], last["gpu_energy (Wh)"]),
				xytext=(dx, dy),
				textcoords="offset points",
				fontsize=10,
				ha="left",
				va="center",
				color="black",
			)

	ax.set_xlabel("Total Output Tokens")
	ax.set_ylabel("GPU Energy (Wh)")
	ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
	ax.tick_params(direction="in", top=True, right=True)

	plt.savefig(output_path, dpi=300, bbox_inches="tight")
	plt.show()


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Plot avg_total_op vs gpu_energy as a scatter plot"
	)
	parser.add_argument(
		"--csv",
		type=Path,
		default=Path("../../performance/performance_all_40k/average_math500.csv"),
		help="Path to CSV file",
	)
	parser.add_argument(
		"--out",
		type=Path,
		default=Path("../../performance/performance_all_40k/avg_total_op_vs_gpu_energy.pdf"),
		help="Path to save the output figure",
	)

	args = parser.parse_args()
	df = load_data(args.csv)
	df = df[df["model"].str.contains(r"(?i)qwen3|deepseek", regex=True)]
	df = df[df["prompt_type"].isin(["baseline", "brief", "eff", 
								#  "budget1k", "budget2k", "budget3k"
								 ])]
	args.out.parent.mkdir(parents=True, exist_ok=True)
	plot_scatter(df, args.out)


if __name__ == "__main__":
	main()
