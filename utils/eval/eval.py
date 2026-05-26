import os
import json
import re
import numpy as np
import pandas as pd
import seaborn as sns
from statistics import median
from datetime import timedelta
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from argparse import ArgumentParser
from transformers import AutoTokenizer
from grader.math500_grader import math500_grader          # OpenAI's grader for MATH500
from grader.gsm8k_grader import gsm8k_grader              # custom gsm8k grader
from grader.gpqa_grader import gpqa_grader                # custom gpqa grader
from grader.aime_grader import aime_grader                # custom aime grader
from grader.answer_extractors import extract_answer, has_answer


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
    "SB_DS1.5B_alpha_2":"Justin6657/SB_DS1.5B_alpha_2",
    "SB_DS7B_alpha_2":"JingyangYi/SB_DS7B_alpha_2",
    }

###########################################################################################################################################
def argparse():
    parser = ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="../../datasets/")
    parser.add_argument("--res_dir", type=str, default="../../temp_outs/temp_outs_all_40k/")
    parser.add_argument("--out_dir", type=str, default="../../performance/performance_all_40k/")
    parser.add_argument('--dataset', type=str, choices=["aime25", "aime24", "gsm8k", "gsm8kTest", "math500", "gpqa", "gpqaDiamond"])
    parser.add_argument('--generate_plots', action='store_true')
    
    return parser.parse_args()

args = argparse()

print("\n")
print("#"*50)
print("#"*50)
print(args)
print("#"*50)

DATADIR = args.data_dir
RESDIR = args.res_dir
OUTDIR = args.out_dir
DATASET = args.dataset
GENERATE_PLOTS = args.generate_plots

subdirs = ["plots/think", "plots/output", "plots/diffculty", "labels", "incorrect", "incomplete", "token_counts"]
paths = [OUTDIR] + [os.path.join(OUTDIR, s) for s in subdirs]

PLOT_THINK_DIR, PLOT_OP_DIR, PLOT_DIFF_DIR, LABEL_DIR, INCOR_DIR, INCOMP_DIR, TOK_DIR = paths[1:]

for p in paths:
    os.makedirs(p, exist_ok=True)

###########################################################################################################################################

def plot_token_histogram(data, title, xlabel, output_path):
    """Plot a histogram with statistics for token counts."""
    if len(data) == 0:
        return
    
    sns.set_theme(style="darkgrid")
    arr = np.array(data)
    med, mean, mini, maxi = np.median(arr), np.mean(arr), np.min(arr), np.max(arr)

    plt.figure(figsize=(8, 5))
    sns.histplot(arr, bins='auto', kde=True, color="#4C72B0", edgecolor="white", alpha=0.9)
    plt.axvline(med, color="#F1620E", linestyle="--", linewidth=2, label=f"median = {med:.0f}")
    plt.axvline(mean, color="#0732F0", linestyle="-.", linewidth=2, label=f"mean = {mean:.1f}")
    plt.axvline(mini, color="#08F708", linestyle="--", linewidth=2, label=f"minimum = {mini:.0f}")
    plt.axvline(maxi, color="#E20C0C", linestyle="-.", linewidth=2, label=f"maximum = {maxi:.1f}")
    plt.title(title, fontsize=12)
    plt.xlabel(xlabel)
    plt.ylabel("Frequency")
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.gca().yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value/1000)}"))
    plt.legend(loc="upper right", fontsize=12)
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close()

###########################################################################################################################################

def plot_difficulty_scatter(count_tot, labels, levels, modelname, output_path):
    """Plot scatter plot of token count vs difficulty level."""
    completed_levels = [levels[i] for i, l in enumerate(labels) if l != -1]
    completed_labels = [l for l in labels if l != -1]

    plot_df = pd.DataFrame({
        "count_tot": count_tot,
        "level": completed_levels,
        "label": completed_labels
    })

    # Colorblind-friendly palette (ColorBrewer RdBu)
    COLOR_CORRECT   = "#2166AC"   # blue
    COLOR_INCORRECT = "#D6604D"   # muted red-orange
    color_map   = {0: COLOR_INCORRECT, 1: COLOR_CORRECT}
    label_names = {0: "Incorrect",     1: "Correct"}

    mean_correct   = plot_df[plot_df["label"] == 1].groupby("level")["count_tot"].mean()
    mean_incorrect = plot_df[plot_df["label"] == 0].groupby("level")["count_tot"].mean()

    sns.set_theme(style="ticks", font="serif", font_scale=1.0)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))

    # Jittered individual points (fixed seed for reproducibility)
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

    # Trend lines connecting mean markers
    if len(mean_correct) > 1:
        ax.plot(mean_correct.index, mean_correct.values,
                color=COLOR_CORRECT, linewidth=2.0, zorder=4)
    if len(mean_incorrect) > 1:
        ax.plot(mean_incorrect.index, mean_incorrect.values,
                color=COLOR_INCORRECT, linewidth=2.0, zorder=4)

    # Mean markers (diamonds with white edge for contrast)
    ax.scatter(mean_correct.index, mean_correct.values,
               s=110, c=COLOR_CORRECT, edgecolors="white", linewidths=1.5,
               marker="D", zorder=5, label="Mean (Correct)")
    ax.scatter(mean_incorrect.index, mean_incorrect.values,
               s=110, c=COLOR_INCORRECT, edgecolors="white", linewidths=1.5,
               marker="D", zorder=5, label="Mean (Incorrect)")

    ax.set_title(modelname, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel("Difficulty Level", fontsize=11)
    ax.set_ylabel("Total Tokens (K)", fontsize=11)
    ax.set_xticks(range(6))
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

###########################################################################################################################################

def grade_dataset_answer(dataset, pred_ans, gold_ans):
    if dataset == "math500":
        return int(math500_grader.grade_answer(pred_ans, gold_ans))
    if dataset == "gsm8k" or dataset == "gsm8kTest":
        return int(gsm8k_grader.grade_answer(pred_ans, gold_ans))
    if dataset in {"aime25", "aime24"}:
        return int(aime_grader.grade_answer(pred_ans, gold_ans))
    if dataset in {"gpqa", "gpqaDiamond"}:
        return int(gpqa_grader.grade_answer(pred_ans, gold_ans))
    return 0

###########################################################################################################################################

def eval(ds):
    outdata = []
    for dn in sorted([dn for dn in next(os.walk(RESDIR))[1]]): 
        # print(dn)
        if "SB" in dn:
            dataset, modelname = dn[:dn.find("_")], dn[dn.find("_")+1:] 
        else:   
            dataset, modelname = dn[:dn.find("_")], dn[dn.rfind('_') + 1:]
        dataset, prompt_type = dataset.split("-")

        if dataset != ds or "det" in dn.lower():
            continue

        # print(dataset, modelname, prompt_type)
        # if prompt_type != "lvlbudget":
        #     continue

        gold_df = pd.read_csv(os.path.join(DATADIR, f"{dataset}-{prompt_type}.csv"))
        if dataset == "gpqa" or dataset == "gpqaDiamond":
            gold_data = [gpqa_grader.normalize_gold_answer(row["Correct Answer"], row["prompt"]) for _, row in gold_df.iterrows()]
        else:
            gold_data = gold_df.answer

        if ds == "gsm8k" or ds == "gsm8kTest":
            gold_data = [gd.split("#### ")[1].replace(",", "") for gd in gold_data]

        try:
            with open(os.path.join(RESDIR, dn, "output_vllm.json")) as fp:
                preddata = json.load(fp)
            ergdata = pd.read_csv(os.path.join(RESDIR, dn, "energy.csv"))
        except FileNotFoundError:
            print("Skipping", dn)
            continue        

        tokenizer = AutoTokenizer.from_pretrained(MODEL_MAP[modelname])
        incorrect_samples, incomplete_samples, count_think, count_tot, labels = [], [], [], [], []

        ################################################## Reasoning Models ##################################################
        if "deepseek" in modelname.lower() or "qwen3" in modelname.lower() or "sb" in modelname.lower():
                for pr, gold_ans in zip(preddata[0], gold_data):  
                    pred_ans = None
                    answer_text = pr.split("</think>")[1] if "</think>" in pr else pr

                    if "</think>" in pr and has_answer(answer_text, dataset):
                        pred_ans = extract_answer(answer_text, dataset)

                    if pred_ans is not None:
                        labels.append(grade_dataset_answer(dataset, pred_ans, gold_ans))
                        count_think.append(len(tokenizer.encode(pr.split("</think>")[0])))      # no. of thinking tokens
                        count_tot.append(len(tokenizer.encode(pr)))                             # no. of total tokens  
                    
                    else:   
                        labels.append(-1) # if the answer is incomplete

                    if labels[-1] == 0:
                        incorrect_samples.append({"gold_ans": str(gold_ans), "pred_ans": str(pred_ans)})
                    elif labels[-1] == -1:
                        incomplete_samples.append({"gold_ans": str(gold_ans), "pred_ans": pr})

        ################################################ Non-reasoning models ################################################
        else:
            for pr, gold_ans in zip(preddata[0], gold_data):         
                pred_ans = None

                if has_answer(pr, dataset):
                    pred_ans = extract_answer(pr, dataset)

                if pred_ans is not None:
                    labels.append(grade_dataset_answer(dataset, pred_ans, gold_ans))
                    count_tot.append(len(tokenizer.encode(pr)))                              # no. of total tokens
                
                else:
                    labels.append(-1) # if the answer is incomplete

                if labels[-1] == 0:
                        incorrect_samples.append({"gold_ans": str(gold_ans), "pred_ans": str(pred_ans)})
                elif labels[-1] == -1:
                    incomplete_samples.append({"gold_ans": str(gold_ans), "pred_ans": pr})

        ################################################# Calculate results #################################################
        labs_comp = [l for l in labels if l != -1]
        labs_all = [0 if l == -1 else l for l in labels]
        count_corr = [ct for ct, l in zip(count_tot, labs_comp) if l == 1]
        
        avg_think = 0.0
        if len(count_think) > 0:
            avg_think = sum(count_think) / len(count_think)
        avg_tot = sum(count_tot) / len(count_tot) if len(count_tot) > 0 else 0.0
        avg_tot_corr = sum(count_corr) / len(count_corr) if len(count_corr) > 0 else 0.0        

        acc_comp = round((sum(labs_comp)/len(labs_comp) * 100), 2) if len(labs_comp) > 0 else 0
        acc_all = round((sum(labs_all)/len(labs_all) * 100), 2) if len(labs_all) > 0 else 0

        ################################################## Energy results ###################################################
        energy_Wh = round((int(ergdata.gpu0_energy[0])*0.2777777)/1000, 2)
        time = str(timedelta(seconds=float(ergdata.elapsed_time[0]))).split('.')[0]

        ################################################### Save results ####################################################
        outdata.append([modelname, prompt_type])
        outdata[-1].append(median(count_think) if len(count_think) > 0 else 0) # median token count in the <think> trace
        outdata[-1].append(round(avg_think, 1))                                # avg token count in the <think> trace
        outdata[-1].append(median(count_tot) if len(count_tot) > 0 else 0)     # median no. of total output tokens
        outdata[-1].append(round(avg_tot, 1))                                  # avg no. of total output tokens
        outdata[-1].append(round(avg_tot_corr, 1))                             # avg no. of total output tokens for correct answers
        # outdata[-1].append(max(count_tot))                                     # max of total output tokens
        outdata[-1].append(len(count_tot))                                     # no. of completed answers
        outdata[-1].append(acc_comp)                                           # accuracy of complted answers 
        outdata[-1].append(acc_all)                                            # total accuracy
        outdata[-1].append(energy_Wh)                                          # energy consumed
        outdata[-1].append(time)                                               # run-time
        
        print(outdata[-1])

        for out_dir, key, data, indent in [
            (LABEL_DIR, "labels", labels, None),
            (INCOR_DIR, "incorrect_answers", incorrect_samples, 2),
            (INCOMP_DIR, "incomplete_answers", incomplete_samples, 2),
        ]:
            with open(os.path.join(out_dir, f"{dataset}-{prompt_type}_{modelname}.json"), "w") as f:
                json.dump({key: data}, f, indent=indent)

        with open(os.path.join(TOK_DIR, f"{dataset}-{prompt_type}_{modelname}.json"), "w") as f:
            json.dump({"count_think": count_think, "count_tot": count_tot}, f, indent=2)

        df = pd.DataFrame(outdata, columns=["model", "prompt_type", "median_think", "avg_think", "median_total_op", "avg_total_op", 
                                            "avg_total_op_correct", "num_comp_ans", "acc_comp", "acc_all", "gpu_energy (Wh)", "time (mm:ss)"])
        df.sort_values(by=["model", "prompt_type"], inplace=True)
        df.to_csv(os.path.join(OUTDIR, f"{dataset}.csv"), index=False)

        #################################################### Generate Plots ####################################################
        if GENERATE_PLOTS:
            plot_token_histogram(
                count_think,
                title=f"Thinking Token Distribution — {modelname}",
                xlabel="Number of thinking tokens",
                output_path=os.path.join(PLOT_THINK_DIR, f"{dataset}-{prompt_type}_{modelname}.png")
            )
            
            plot_token_histogram(
                count_tot,
                title=f"Total Output Token Distribution — {modelname}",
                xlabel="Number of tokens",
                output_path=os.path.join(PLOT_OP_DIR, f"{dataset}-{prompt_type}_{modelname}.png")
            )

            if dataset == "math500":
                gold_df = pd.read_csv(os.path.join(DATADIR, f"{dataset}-{prompt_type}.csv"))
                levels = gold_df["level"].tolist()
                plot_difficulty_scatter(
                    count_tot, labels, levels, modelname,
                    output_path=os.path.join(PLOT_DIFF_DIR, f"{dataset}-{prompt_type}_{modelname}_output.png")
                )


###########################################################################################################################################

if __name__ == "__main__":
    
    eval(DATASET)