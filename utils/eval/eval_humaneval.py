import os
import json
import numpy as np
import pandas as pd
import seaborn as sns
from statistics import median
from datetime import timedelta
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from argparse import ArgumentParser
from pathlib import Path
from transformers import AutoTokenizer

from extract_humaneval_codes import extract_code, load_responses, write_jsonl as write_extracted_jsonl
from grader.human_eval.evaluation import evaluate_functional_correctness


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
    "SB_DS1.5B_alpha_2": "Justin6657/SB_DS1.5B_alpha_2",
    "SB_DS7B_alpha_2": "JingyangYi/SB_DS7B_alpha_2",
}

###########################################################################################################################################


def argparse():
    parser = ArgumentParser()
    parser.add_argument("--res_dir", type=str, default="../../temp_outs/temp_outs_all_40k/")
    parser.add_argument("--out_dir", type=str, default="../../performance/performance_all_40k/")
    parser.add_argument("--n_workers", type=int, default=4, help="Number of workers for functional correctness evaluation.")
    parser.add_argument("--timeout", type=float, default=3.0, help="Timeout per test case (seconds).")
    parser.add_argument("--generate_plots", action="store_true")
    return parser.parse_args()


args = argparse()

print("\n")
print("#" * 50)
print("#" * 50)
print(args)
print("#" * 50)

RESDIR = args.res_dir
OUTDIR = args.out_dir
GENERATE_PLOTS = args.generate_plots

subdirs = ["plots/think", "plots/output", "labels", "token_counts"]
paths = [OUTDIR] + [os.path.join(OUTDIR, s) for s in subdirs]

PLOT_THINK_DIR, PLOT_OP_DIR, LABEL_DIR, TOK_DIR = paths[1:]

for p in paths:
    os.makedirs(p, exist_ok=True)

###########################################################################################################################################


def plot_token_histogram(data, title, xlabel, output_path):
    if len(data) == 0:
        return

    sns.set_theme(style="darkgrid")
    arr = np.array(data)
    med, mean, mini, maxi = np.median(arr), np.mean(arr), np.min(arr), np.max(arr)

    plt.figure(figsize=(8, 5))
    sns.histplot(arr, bins="auto", kde=True, color="#4C72B0", edgecolor="white", alpha=0.9)
    plt.axvline(med, color="#F1620E", linestyle="--", linewidth=2, label=f"median = {med:.0f}")
    plt.axvline(mean, color="#0732F0", linestyle="-.", linewidth=2, label=f"mean = {mean:.1f}")
    plt.axvline(mini, color="#08F708", linestyle="--", linewidth=2, label=f"minimum = {mini:.0f}")
    plt.axvline(maxi, color="#E20C0C", linestyle="-.", linewidth=2, label=f"maximum = {maxi:.1f}")
    plt.title(title, fontsize=12)
    plt.xlabel(xlabel)
    plt.ylabel("Frequency")
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.gca().yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value / 1000)}"))
    plt.legend(loc="upper right", fontsize=12)
    plt.tight_layout()

    plt.savefig(output_path, dpi=150)
    plt.close()


###########################################################################################################################################


def eval_humaneval():
    outdata = []
    for dn in sorted([dn for dn in next(os.walk(RESDIR))[1]]):
        if "SB" in dn:
            dataset, modelname = dn[: dn.find("_")], dn[dn.find("_") + 1 :]
        else:
            dataset, modelname = dn[: dn.find("_")], dn[dn.rfind("_") + 1 :]
        dataset, prompt_type = dataset.split("-")

        if dataset != "humaneval" or "det" in dn.lower():
            continue

        json_path = Path(os.path.join(RESDIR, dn, "output_vllm.json"))
        try:
            responses = load_responses(json_path)
            ergdata = pd.read_csv(os.path.join(RESDIR, dn, "energy.csv"))
        except FileNotFoundError:
            print("Skipping", dn)
            continue

        # Step 1: Extract code completions and write jsonl
        records = [
            {"task_id": f"HumanEval/{i}", "completion": extract_code(r)}
            for i, r in enumerate(responses)
        ]
        extracted_path = json_path.with_name("extracted_codes.jsonl")
        write_extracted_jsonl(extracted_path, records)

        # Step 2: Run functional correctness grader → pass@1
        per_problem_passed = {}
        try:
            pass_at_k = evaluate_functional_correctness(
                str(extracted_path), k=[1], n_workers=args.n_workers, timeout=args.timeout
            )
            pass1 = round(pass_at_k.get("pass@1", 0.0) * 100, 2)
            results_path = Path(str(extracted_path) + "_results.jsonl")
            if results_path.exists():
                with open(results_path) as f:
                    for line in f:
                        item = json.loads(line)
                        per_problem_passed[item["task_id"]] = item["passed"]
        except AssertionError as exc:
            print(f"Grader assertion failed for {dn}: {exc}")
            pass1 = float("nan")

        # Step 3: Count tokens
        tokenizer = AutoTokenizer.from_pretrained(MODEL_MAP[modelname])
        count_think, count_tot = [], []

        is_reasoning = "deepseek" in modelname.lower() or "qwen3" in modelname.lower() or "SB" in modelname

        for pr in responses:
            count_tot.append(len(tokenizer.encode(pr)))
            if is_reasoning and "</think>" in pr:
                count_think.append(len(tokenizer.encode(pr.split("</think>")[0])))

        avg_think = sum(count_think) / len(count_think) if count_think else 0.0
        avg_tot = sum(count_tot) / len(count_tot) if count_tot else 0.0
        labels = [int(per_problem_passed.get(f"HumanEval/{i}", False)) for i in range(len(responses))]
        count_corr = [ct for ct, l in zip(count_tot, labels) if l == 1]
        avg_tot_corr = sum(count_corr) / len(count_corr) if count_corr else 0.0

        # Step 4: Energy metrics
        energy_Wh = round((int(ergdata.gpu0_energy[0]) * 0.2777777) / 1000, 2)
        time = str(timedelta(seconds=float(ergdata.elapsed_time[0]))).split(".")[0]

        # Step 5: Accumulate results
        row = [modelname, prompt_type]
        row.append(median(count_think) if count_think else 0)  # median thinking tokens
        row.append(round(avg_think, 1))                         # avg thinking tokens
        row.append(median(count_tot) if count_tot else 0)       # median total output tokens
        row.append(round(avg_tot, 1))                           # avg total output tokens
        row.append(round(avg_tot_corr, 1))                      # avg total output tokens for correct answers
        row.append(len(responses))                              # number of problems attempted
        row.append(pass1)                                       # pass@1 (%)
        row.append(energy_Wh)                                   # energy (Wh)
        row.append(time)                                        # run-time
        outdata.append(row)

        print(outdata[-1])

        with open(os.path.join(LABEL_DIR, f"humaneval-{prompt_type}_{modelname}.json"), "w") as f:
            json.dump({"pass@1": pass1, "pass_at_k": {k: round(v * 100, 2) for k, v in pass_at_k.items()}}, f, indent=2)

        with open(os.path.join(TOK_DIR, f"humaneval-{prompt_type}_{modelname}.json"), "w") as f:
            json.dump({"count_think": count_think, "count_tot": count_tot}, f, indent=2)

        df = pd.DataFrame(
            outdata,
            columns=[
                "model", "prompt_type",
                "median_think", "avg_think",
                "median_total_op", "avg_total_op", "avg_total_op_correct",
                "num_problems",
                "pass@1 (%)",
                "gpu_energy (Wh)", "time (mm:ss)",
            ],
        )
        df.sort_values(by=["model", "prompt_type"], inplace=True)
        df.to_csv(os.path.join(OUTDIR, "humaneval.csv"), index=False)

        if GENERATE_PLOTS:
            plot_token_histogram(
                count_think,
                title=f"Thinking Token Distribution — {modelname}",
                xlabel="Number of thinking tokens",
                output_path=os.path.join(PLOT_THINK_DIR, f"humaneval-{prompt_type}_{modelname}.png"),
            )
            plot_token_histogram(
                count_tot,
                title=f"Total Output Token Distribution — {modelname}",
                xlabel="Number of tokens",
                output_path=os.path.join(PLOT_OP_DIR, f"humaneval-{prompt_type}_{modelname}.png"),
            )


###########################################################################################################################################

if __name__ == "__main__":
    eval_humaneval()
