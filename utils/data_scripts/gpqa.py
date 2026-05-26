import os
import random
import pandas as pd
from datasets import load_dataset
from argparse import ArgumentParser

random.seed(42)

def argparse():
    parser = ArgumentParser()
    parser.add_argument("--base_prompt", type=str, default= "Please reason step by step, and put your final answer within \\boxed{{}}.\n")
    parser.add_argument("--prompt_type", type=str, default= "temp")
    parser.add_argument("--out_dir", type=str, default= "../../datasets/std_infer/")
    
    return parser.parse_args()

################################################################################################################################################################################

args = argparse()
OUTDIR = args.out_dir
BASE_PROMPT = args.base_prompt
PROMPT_TYPE = args.prompt_type

if not os.path.exists(OUTDIR):
    os.makedirs(OUTDIR)

################################################################################################################################################################################

raw_data = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
raw_data = pd.DataFrame.from_records(raw_data)

# print(raw_data.head())
CHOICE_LABELS = ["A", "B", "C", "D"]

prompts = []
for _, row in raw_data.iterrows():
    problem = row["Question"]
    choices = [
        row.get("Correct Answer", row.get("Correct_Answer")),
        row.get("Incorrect Answer 1", row.get("Incorrect_Answer_1")),
        row.get("Incorrect Answer 2", row.get("Incorrect_Answer_2")),
        row.get("Incorrect Answer 3", row.get("Incorrect_Answer_3")),
    ]
    choices = [str(choice) for choice in choices if pd.notna(choice)]

    random.shuffle(choices)

    choices_block = "\n".join(f"({lbl}) {txt}" for lbl, txt in zip(CHOICE_LABELS, choices))

    if "Among the following exoplanets, which one has the highest density?" in problem:
        prompt = f"Answer the following Multiple Choice Question\n\nQuestion: {problem}\n\n{BASE_PROMPT}"
    else:
        prompt = f"Answer the following Multiple Choice Question\n\nQuestion: {problem}\n\n{choices_block}\n\n{BASE_PROMPT}"
    prompts.append(prompt)

raw_data["prompt"] = prompts

raw_data = raw_data[["Question", "Correct Answer", "prompt"]]

raw_data.to_csv(os.path.join(OUTDIR, f"gpqaDiamond-{PROMPT_TYPE}.csv"), index=False)