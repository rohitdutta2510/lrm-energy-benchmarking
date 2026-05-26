import os
import pandas as pd
from datasets import load_dataset
from argparse import ArgumentParser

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

raw_data = load_dataset("HuggingFaceH4/MATH-500", split="test")
raw_data = pd.DataFrame.from_records(raw_data)
# raw_data.drop(columns=["subject", "level", "unique_id"], inplace=True)

# prompts = [BASE_PROMPT + problem + "\n\nSolution:" for problem in raw_data["problem"]]
prompts = [BASE_PROMPT + problem for problem in raw_data["problem"]]
raw_data["prompt"] = prompts

raw_data.to_csv(os.path.join(OUTDIR, f"math500-{PROMPT_TYPE}.csv"), index=False)