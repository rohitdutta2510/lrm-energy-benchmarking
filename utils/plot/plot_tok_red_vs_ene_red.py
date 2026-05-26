import argparse
import os
from pathlib import Path

if not os.environ.get("DISPLAY"):
	import matplotlib

	matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

# Colorblind-safe, print-friendly palette (Paul Tol / ColorBrewer)
_PALETTE = [
	"#2166ac",
	"#d6604d",
	"#4dac26",
	"#7b3294",
	"#f59f00",
	"#1a9641",
	"#b2182b",
	"#542788",
	"#e08214",
	"#006837",
]
_MARKERS = ["o", "s", "^", "D", "P", "X", "v", "<", ">", "*"]

mpl.rcParams.update(
	{
		"font.family": "serif",
		"font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
		"font.size": 10,
		"axes.labelsize": 11,
		"xtick.labelsize": 9,
		"ytick.labelsize": 9,
		"legend.fontsize": 9,
		"legend.title_fontsize": 9,
		"axes.spines.top": False,
		"axes.spines.right": False,
		"axes.linewidth": 0.8,
		"xtick.major.width": 0.8,
		"ytick.major.width": 0.8,
		"grid.linewidth": 0.5,
		"grid.color": "#cccccc",
		"grid.linestyle": "--",
		"grid.alpha": 0.65,
	}
)


def load_data(csv_path: Path) -> pd.DataFrame:
	df = pd.read_csv(csv_path, skipinitialspace=True)
	df.columns = [col.strip() for col in df.columns]

	for col in ["model", "prompt_type"]:
		if col in df.columns:
			df[col] = df[col].astype(str).str.strip()

	for col in ["avg_total_op_pct_change", "gpu_energy (Wh)_pct_change"]:
		df[col] = pd.to_numeric(df[col], errors="coerce")

	return df.dropna(subset=["avg_total_op_pct_change", "gpu_energy (Wh)_pct_change"])


def plot_token_vs_energy_reduction(df: pd.DataFrame, output_path: Path, dataset_name: str) -> None:
	fig, ax = plt.subplots(figsize=(6.5, 4.5))

	correlation = df["avg_total_op_pct_change"].corr(df["gpu_energy (Wh)_pct_change"])
	if pd.notna(correlation):
		print(f"Pearson r between avg_total_op_pct_change and gpu_energy (Wh)_pct_change: {correlation:.4f}")
	else:
		print("Pearson correlation could not be computed: insufficient valid data")

	models = sorted(df["model"].unique()) if "model" in df.columns else []
	prompt_types = sorted(df["prompt_type"].unique()) if "prompt_type" in df.columns else []
	model_to_color = {m: _PALETTE[i % len(_PALETTE)] for i, m in enumerate(models)}
	prompt_to_marker = {pt: _MARKERS[i % len(_MARKERS)] for i, pt in enumerate(prompt_types)}

	for model, group in df.groupby("model"):
		group = group.sort_values("avg_total_op_pct_change")
		ax.plot(
			group["avg_total_op_pct_change"],
			group["gpu_energy (Wh)_pct_change"],
			linestyle=":",
			linewidth=0.9,
			color=model_to_color.get(model, "#888888"),
			alpha=0.5,
			zorder=1,
		)

	for _, row in df.iterrows():
		ax.scatter(
			row["avg_total_op_pct_change"],
			row["gpu_energy (Wh)_pct_change"],
			s=85,
			marker=prompt_to_marker.get(row["prompt_type"], "o"),
			color=model_to_color.get(row["model"], "#888888"),
			edgecolors="white",
			linewidths=0.5,
			alpha=0.92,
			zorder=2,
		)

	ax.axhline(0, color="#777777", linewidth=0.8, linestyle="--", alpha=0.55, zorder=0)
	ax.axvline(0, color="#777777", linewidth=0.8, linestyle="--", alpha=0.55, zorder=0)

	model_handles = [
		Line2D(
			[0],
			[0],
			marker="o",
			linestyle="",
			color=model_to_color[m],
			markeredgecolor="white",
			markeredgewidth=0.4,
			label=m,
			markersize=7,
		)
		for m in models
	]
	prompt_handles = [
		Line2D(
			[0],
			[0],
			marker=prompt_to_marker[pt],
			linestyle="",
			color="#333333",
			label=pt,
			markersize=7,
		)
		for pt in prompt_types
	]

	leg1 = ax.legend(
		handles=model_handles,
		title="Model",
		loc="lower right",
		frameon=True,
		framealpha=0.95,
		edgecolor="#cccccc",
		handletextpad=0.4,
		labelspacing=0.3,
		borderpad=0.5,
	)
	leg1.get_title().set_fontweight("bold")
	ax.add_artist(leg1)

	leg2 = ax.legend(
		handles=prompt_handles,
		title="Prompt Type",
		loc="upper left",
		frameon=True,
		framealpha=0.95,
		edgecolor="#cccccc",
		handletextpad=0.4,
		labelspacing=0.3,
		borderpad=0.5,
	)
	leg2.get_title().set_fontweight("bold")

	if pd.notna(correlation):
		ax.text(
			0.98,
			0.98,
			f"$r = {correlation:.3f}$",
			transform=ax.transAxes,
			ha="right",
			va="top",
			fontsize=9,
			bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.92, edgecolor="#cccccc", linewidth=0.7),
		)

	ax.text(
		0.5,
		0.03,
		dataset_name.upper(),
		transform=ax.transAxes,
		ha="center",
		va="bottom",
		fontsize=8,
		fontweight="bold",
		color="#666666",
	)

	ax.set_xlabel("Token Reduction (%)")
	ax.set_ylabel("GPU Energy Savings (%)")
	ax.tick_params(axis="both", which="both", direction="in", length=3)
	ax.grid(True)

	fig.tight_layout()
	fig.savefig(output_path, dpi=600, bbox_inches="tight")
	if os.environ.get("DISPLAY"):
		plt.show()
	plt.close(fig)


def main() -> None:
	parser = argparse.ArgumentParser(description="Plot token reduction vs energy reduction for a dataset")
	parser.add_argument("--dataset", type=str, default="math500", help="Dataset name, e.g. math500")
	parser.add_argument(
		"--csv",
		type=Path,
		default=None,
		help="Optional explicit path to the CSV file",
	)
	parser.add_argument(
		"--out",
		type=Path,
		default=None,
		help="Optional output path for the PNG figure",
	)

	args = parser.parse_args()
	base_dir = Path(__file__).resolve().parents[2] / "performance" / "performance_all_40k"
	csv_path = args.csv if args.csv is not None else base_dir / f"average_{args.dataset}.csv"
	output_path = args.out if args.out is not None else base_dir / f"tok_red_vs_ene_red_{args.dataset}.pdf"

	df = load_data(csv_path)
	if "model" in df.columns:
		df = df[df["model"].str.contains("deepseek|qwen3", case=False, na=False)]
	output_path.parent.mkdir(parents=True, exist_ok=True)
	plot_token_vs_energy_reduction(df, output_path, args.dataset)


if __name__ == "__main__":
	main()
