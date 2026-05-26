import os
import pandas as pd
from datasets import load_dataset
from argparse import ArgumentParser


def argparse():
    parser = ArgumentParser()
    parser.add_argument(
        "--base_prompt",
        type=str,
        default="You will be given a problem. Please reason step by step, use less than {budget} tokens and put your final answer within \\boxed{{}}.\n\n",
    )
    parser.add_argument("--prompt_type", type=str, default="lvlbudget")
    parser.add_argument("--model_alias", type=str)
    parser.add_argument("--out_dir", type=str, default="../../datasets/diff_budget/")
    parser.add_argument("--budget_l1", type=int, required=True)
    parser.add_argument("--budget_l2", type=int, required=True)
    parser.add_argument("--budget_l3", type=int, required=True)
    parser.add_argument("--budget_l4", type=int, required=True)
    parser.add_argument("--budget_l5", type=int, required=True)

    return parser.parse_args()


def get_budget_for_level(level, budget_map):
    level = int(level)
    if level not in budget_map:
        raise ValueError(f"Unsupported level: {level}")
    return budget_map[level]


################################################################################################################################################################################

args = argparse()
OUTDIR = args.out_dir
BASE_PROMPT = args.base_prompt
PROMPT_TYPE = args.prompt_type
ALIAS = args.model_alias

budget_map = {
    1: args.budget_l1,
    2: args.budget_l2,
    3: args.budget_l3,
    4: args.budget_l4,
    5: args.budget_l5,
}

if not os.path.exists(OUTDIR):
    os.makedirs(OUTDIR)

################################################################################################################################################################################

raw_data = load_dataset("HuggingFaceH4/MATH-500", split="test")
raw_data = pd.DataFrame.from_records(raw_data)

prompts = [
    BASE_PROMPT.format(budget=get_budget_for_level(level, budget_map)) + problem
    for level, problem in zip(raw_data["level"], raw_data["problem"])
]
raw_data["prompt"] = prompts

raw_data.to_csv(os.path.join(OUTDIR, f"math500-{PROMPT_TYPE}{ALIAS}.csv"), index=False)