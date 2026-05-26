import os
import re
import json
import pandas as pd
import matplotlib.pyplot as plt
from statistics import median
from argparse import ArgumentParser
from transformers import AutoTokenizer
from grader.math500_grader import math500_grader  


MODEL_MAP = {
    "Qwen3-0.6B":"Qwen/Qwen3-0.6B",
    "Qwen3-4B":"Qwen/Qwen3-4B",
    "Qwen3-8B":"Qwen/Qwen3-8B",
    "Qwen3-14B":"Qwen/Qwen3-14B",
    "Qwen3-4B-Thinking-2507":"Qwen/Qwen3-4B-Thinking-2507",
    "gpt-oss-20b-low":"openai/gpt-oss-20b",
    "gpt-oss-20b-medium":"openai/gpt-oss-20b",
    "gpt-oss-20b-high":"openai/gpt-oss-20b",
    "Llama-3.1-8B-Instruct":"meta-llama/Llama-3.1-8B-Instruct",
    "Llama-3.2-3B-Instruct":"meta-llama/Llama-3.2-3B-Instruct",
    "gemma-3-4b-it":"google/gemma-3-4b-it",
    "gemma-3-12b-it":"google/gemma-3-12b-it",
    "DeepSeek-R1-Distill-Qwen-1.5B":"deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "DeepSeek-R1-Distill-Qwen-7B":"deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "DeepSeek-R1-Distill-Qwen-14B":"deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    }

###########################################################################################################################################

def argparse():
    parser = ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="../../datasets/std_infer")
    parser.add_argument("--res_dir", type=str, default="../../temp_outs/temp_outs_all_40k/exp_1/")
    parser.add_argument("--out_dir", type=str, default="../../performance/performance_all_40k/exp_1/")
    return parser.parse_args()

###########################################################################################################################################

def get_difficulty_category(level):
    """Map level (1-5) to difficulty category."""
    if level in [1, 2]:
        return "easy"
    elif level == 3:
        return "medium"
    else:  # 4, 5
        return "hard"

###########################################################################################################################################

def plot_difficulty_histogram(difficulty_stats, modelname, prompt_type, outdir):
    """Plot histogram distribution of count_tot for easy, medium, and hard."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {"easy": "#2ecc71", "medium": "#f39c12", "hard": "#e74c3c"}

    for diff in ["easy", "medium", "hard"]:
        tokens = difficulty_stats[diff]
        if len(tokens) > 0:
            ax.hist(tokens, bins=30, color=colors[diff], edgecolor='black', alpha=0.5,
                    label=f'{diff.capitalize()} (n={len(tokens)}, median={median(tokens):.0f})')

    ax.set_xlabel("Token Count (count_tot)")
    ax.set_ylabel("Frequency")
    ax.set_title(f"{modelname} - {prompt_type}", fontsize=14, fontweight='bold')
    ax.legend()
    plt.tight_layout()

    hist_path = os.path.join(outdir, f"{modelname}_{prompt_type}.png")
    plt.savefig(hist_path, dpi=150)
    plt.close()
    # print(f"Histogram saved to {hist_path}")

###########################################################################################################################################

def extract_boxed_answer(text):
    matches = re.findall(r"\\boxed\{(.*)\}", text)
    if not matches:
        return None
    return matches[-1].strip()

###########################################################################################################################################

def eval_math500_difficulty():
    args = argparse()
    DATADIR = args.data_dir
    RESDIR = args.res_dir
    OUTDIR = args.out_dir

    subdirs = ["plots/diff_binned"]
    paths = [OUTDIR] + [os.path.join(OUTDIR, s) for s in subdirs]

    for p in paths:
        os.makedirs(p, exist_ok=True)

    PLOT_BIN_DIR = paths[1]

    results = []

    for dn in sorted([dn for dn in next(os.walk(RESDIR))[1]]):
        # print(dn)
        dataset, modelname = dn[:dn.find("_")], dn[dn.rfind('_') + 1:]
        dataset, prompt_type = dataset.split("-")

        if dataset != "math500":
            continue

        gold_df = pd.read_csv(os.path.join(DATADIR, f"{dataset}-{prompt_type}.csv"))
        gold_data = gold_df.answer
        levels = gold_df["level"].tolist()

        try:
            with open(os.path.join(RESDIR, dn, "output_vllm.json")) as fp:
                preddata = json.load(fp)
        except FileNotFoundError:
            print("Skipping", dn)
            continue

        tokenizer = AutoTokenizer.from_pretrained(MODEL_MAP[modelname])
        count_think, count_tot, labels = [], [], []

        ################################################## Reasoning Models ##################################################
        if "deepseek" in modelname.lower() or "qwen3" in modelname.lower():
            for pr, gold_ans in zip(preddata[0], gold_data):
                if "</think>" in pr and len(re.findall(r'boxed\{([^}]*)\}', pr.split("</think>")[1])) > 0:
                    pred_ans = extract_boxed_answer(pr.split("</think>")[1])
                    labels.append(int(math500_grader.grade_answer(pred_ans, gold_ans)))
                    count_think.append(len(tokenizer.encode(pr.split("</think>")[0])))
                    count_tot.append(len(tokenizer.encode(pr)))
                else:
                    labels.append(-1)
                    count_think.append(None)
                    count_tot.append(None)

        ################################################ Non-reasoning models ################################################
        else:
            for pr, gold_ans in zip(preddata[0], gold_data):
                if len(re.findall(r'boxed\{([^}]*)\}', pr)) > 0:
                    pred_ans = extract_boxed_answer(pr)
                    labels.append(int(math500_grader.grade_answer(pred_ans, gold_ans)))
                    count_think.append(None)
                    count_tot.append(len(tokenizer.encode(pr)))
                else:
                    labels.append(-1)
                    count_think.append(None)
                    count_tot.append(None)

        ################################################# Calculate results #################################################
        # Group by difficulty and compute stats for correct answers
        difficulty_stats = {"easy": [], "medium": [], "hard": []}

        for i, (label, tot) in enumerate(zip(labels, count_tot)):
            if label == 1 and tot is not None:  # correct answers only
                difficulty = get_difficulty_category(levels[i])
                difficulty_stats[difficulty].append(tot)

        # Plot histogram
        plot_difficulty_histogram(difficulty_stats, modelname, prompt_type, PLOT_BIN_DIR)

        model_result = {
            "model": modelname,
            "prompt_type": prompt_type,
        }

        for diff in ["easy", "medium", "hard"]:
            tokens = difficulty_stats[diff]
            if len(tokens) > 0:
                model_result[f"{diff}_min"] = min(tokens)
                model_result[f"{diff}_max"] = max(tokens)
                model_result[f"{diff}_median"] = median(tokens)
                model_result[f"{diff}_count"] = len(tokens)
            else:
                model_result[f"{diff}_min"] = None
                model_result[f"{diff}_max"] = None
                model_result[f"{diff}_median"] = None
                model_result[f"{diff}_count"] = 0

        results.append(model_result)
        print(results[-1])

        ################################################### Save results ####################################################
        df = pd.DataFrame(results)
        df.sort_values(by=["model", "prompt_type"], inplace=True)
        df.to_csv(os.path.join(OUTDIR, "math500_diff_stats.csv"), index=False)
        # print(f"\nResults saved to {os.path.join(OUTDIR, 'math500_diff_stats.csv')}")

###########################################################################################################################################

if __name__ == "__main__":
    eval_math500_difficulty()
