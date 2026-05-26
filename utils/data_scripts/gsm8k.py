import os
import pandas as pd
from datasets import load_dataset
from argparse import ArgumentParser

SPLIT = "test"

def argparse():
    parser = ArgumentParser()
    parser.add_argument("--base_prompt", type=str, default= "You will be given a problem. Please reason step by step, and put your final answer within \\boxed{{}}\n.")
    parser.add_argument("--prompt_type", type=str, default= "temp")
    parser.add_argument("--out_dir", type=str, default= "../temp_outs/temp_outs_default/")
    
    return parser.parse_args()

################################################################################################################################################################################

args = argparse()
OUTDIR = args.out_dir
BASE_PROMPT = args.base_prompt
PROMPT_TYPE = args.prompt_type

if not os.path.exists(OUTDIR):
    os.makedirs(OUTDIR)

################################################################################################################################################################################

raw_data = load_dataset("openai/gsm8k", "main", split=SPLIT)
raw_data = pd.DataFrame.from_records(raw_data)

# prompts = [BASE_PROMPT + problem + "\n\nSolution:" for problem in raw_data["problem"]]
prompts = [BASE_PROMPT + problem for problem in raw_data["question"]]
raw_data["prompt"] = prompts

raw_data.to_csv(os.path.join(OUTDIR, f"gsm8kTest-{PROMPT_TYPE}.csv"), index=False)