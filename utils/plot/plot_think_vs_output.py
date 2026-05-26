import os
import json
import numpy as np
import matplotlib.pyplot as plt
from argparse import ArgumentParser

def argparse():
    parser = ArgumentParser()
    parser.add_argument("--dir", type=str, default="../../performance/performance_all_40k_new/exp_5/")
    return parser.parse_args()

args = argparse()

DATA_DIR = os.path.join(args.dir, "token_counts")
OUTDIR = os.path.join(args.dir, "plots", "think_output")
if not os.path.exists(OUTDIR):
    os.makedirs(OUTDIR)

for dn in sorted([dn for dn in next(os.walk(DATA_DIR))[2]]): 
    if "gpt-oss" in dn.lower() or "llama" in dn.lower() or "gemma" in dn.lower():
        continue

    with open(os.path.join(DATA_DIR, dn), "r") as f:
        data = json.load(f)

    count_think = np.array(data["count_think"])
    count_tot = np.array(data["count_tot"])
    count_op = count_tot - count_think

    # Plot both scatter plots in subplots for better visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Subplot 1: count_tot vs count_think
    ax1.scatter(count_think, count_tot, alpha=0.6, s=50, color="steelblue", edgecolors="navy", linewidth=0.5)
    ax1.set_xlabel("No. of tokens inside <think> trace", fontsize=12)
    ax1.set_ylabel("No. of total generated tokens", fontsize=12)
    # ax1.set_title("count_tot vs count_think", fontsize=13, fontweight="bold")
    ax1.grid(True, alpha=0.3)

    # Subplot 2: count_op vs count_think
    ax2.scatter(count_think, count_op, alpha=0.6, s=50, color="coral", edgecolors="darkred", linewidth=0.5)
    ax2.set_xlabel("No. of tokens inside <think> trace", fontsize=12)
    ax2.set_ylabel("No. of tokens outside <think> trace", fontsize=12)
    # ax2.set_title("count_op vs count_think", fontsize=13, fontweight="bold")
    ax2.grid(True, alpha=0.3)

    fig.suptitle(f"{dn.split('.json')[0]}", fontsize=16, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"{dn.split('.json')[0]}.png"), dpi=150, bbox_inches='tight')
    plt.close()

    # Print ranges for reference
    # print(f"count_tot range: {count_tot.min()} - {count_tot.max()} (span: {count_tot.max() - count_tot.min()})")
    # print(f"count_op range: {count_op.min()} - {count_op.max()} (span: {count_op.max() - count_op.min()})")