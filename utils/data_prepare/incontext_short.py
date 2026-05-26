import os
import json
import pandas as pd
from argparse import ArgumentParser

MODEL_MAP = {
    "Qwen3-0.6B": "Qwen/Qwen3-0.6B",
    "Qwen3-4B": "Qwen/Qwen3-4B",
    "Qwen3-8B": "Qwen/Qwen3-8B",
    "gpt-oss-20b-low": "openai/gpt-oss-20b",
    "gpt-oss-20b-medium": "openai/gpt-oss-20b",
    "gpt-oss-20b-high": "openai/gpt-oss-20b",
    "Llama-3.1-8B-Instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "DeepSeek-R1-Distill-Qwen-1.5B": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "DeepSeek-R1-Distill-Qwen-7B": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
}

###########################################################################################################################################
def argparse():
    parser = ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="../../datasets/std_infer/")
    parser.add_argument("--res_dir", type=str, default="../../temp_outs/temp_outs_all_40k/exp_1")
    parser.add_argument("--lab_dir", type=str, default="../../performance/performance_all_40k/exp_1/labels")
    parser.add_argument("--out_dir", type=str, default="../../datasets/incontext/short/")

    return parser.parse_args()


args = argparse()

print("\n")
print("#" * 50)
print("#" * 50)
print(args)
print("#" * 50)

DATADIR = args.data_dir
RESDIR = args.res_dir
LABDIR = args.lab_dir
OUTDIR = args.out_dir

if not os.path.exists(OUTDIR):
    os.makedirs(OUTDIR)

###########################################################################################################################################


def answer_length(answer):
    return len(str(answer).split())


def create_dataset():

    for dn in sorted([dn for dn in next(os.walk(RESDIR))[1]]):
        outdata = []

        dataset, modelname = dn[: dn.find("_")], dn[dn.rfind("_") + 1 :]
        dataset, prompt_type = dataset.split("-")

        if dataset != "math500" or "eff" not in dn.lower():
            continue

        golddata = pd.read_csv(os.path.join(DATADIR, f"{dataset}-{prompt_type}.csv"))

        try:
            with open(os.path.join(RESDIR, dn, "output_vllm.json")) as fp:
                preddata = json.load(fp)[0]

            with open(os.path.join(LABDIR, f"{dataset}-{prompt_type}_{modelname}.json")) as fp:
                labels = json.load(fp)["labels"]

        except FileNotFoundError:
            print("Skipping", dn)
            continue

        if not (len(golddata) == len(preddata) == len(labels)):
            print(f"Skipping {dn}: length mismatch among golddata, preddata, labels")
            continue

        problems = golddata["problem"].tolist()
        answers = golddata["answer"].tolist()
        levels = golddata["level"].to_numpy()
        labels_array = pd.Series(labels).to_numpy()

        for idx, pb in enumerate(problems):
            same_level_correct = [
                candidate_idx
                for candidate_idx in range(len(problems))
                if candidate_idx != idx and levels[candidate_idx] == levels[idx] and labels_array[candidate_idx] == 1
            ]

            matched_problem, matched_answer, matched_answer_length = None, None, None

            if same_level_correct:
                best_idx = min(
                    same_level_correct,
                    key=lambda candidate_idx: (answer_length(preddata[candidate_idx]), candidate_idx),
                )
                matched_problem = problems[best_idx]
                matched_answer = preddata[best_idx]
                matched_answer_length = int(answer_length(matched_answer))

            outdata.append(
                {
                    "problem": pb,
                    "level": int(levels[idx]),
                    "matched_problem": matched_problem,
                    "matched_answer": matched_answer,
                    "matched_answer_length": matched_answer_length,
                    "answer": answers[idx],
                }
            )

        outdf = pd.DataFrame(
            outdata,
            columns=["problem", "level", "matched_problem", "matched_answer", "matched_answer_length", "answer"],
        )
        outpath = os.path.join(OUTDIR, f"{modelname}.csv")
        outdf.to_csv(outpath, index=False)
        print(f"Saved {len(outdf)} rows to {outpath}")


###########################################################################################################################################

if __name__ == "__main__":

    create_dataset()