import os
import pandas as pd
from datasets import load_dataset
from argparse import ArgumentParser

def argparse():
    parser = ArgumentParser()
    parser.add_argument("--base_prompt", type=str, default= "Complete the following python code:\n")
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

raw_data = load_dataset("openai_humaneval")
raw_data = pd.DataFrame.from_records(raw_data["test"])

prompts = [BASE_PROMPT + problem for problem in raw_data["prompt"]]
raw_data["prompt"] = prompts

raw_data.to_csv(os.path.join(OUTDIR, f"humaneval-{PROMPT_TYPE}.csv"), index=False)