import os
import pandas as pd
from datasets import load_dataset
from argparse import ArgumentParser

def argparse():
    parser = ArgumentParser()
    parser.add_argument("--base_prompt", type=str, default= "You will be given a problem. Please reason step by step, and put your final answer within \\boxed{{}}\n.")
    parser.add_argument("--prompt_type", type=str, default= "ic_temp")
    parser.add_argument("--data_dir", type=str, default= "../../datasets/incontext/short/")
    parser.add_argument("--out_dir", type=str, default= "../../datasets/ic_inference/short")
    
    return parser.parse_args()

MODEL_MAP = {
    "Qwen3-0.6B":"Qw0.6B",
    "Qwen3-4B":"Qw4B",
    "Qwen3-8B":"Qw8B",
    "Qwen3-14B":"Qw14B",
    "gpt-oss-20b-low":"gptlow",
    "gpt-oss-20b-medium":"gptmedium",
    "gpt-oss-20b-high":"gpthigh",
    # "Llama-3.1-8B-Instruct":"meta-llama/Llama-3.1-8B-Instruct",
    "DeepSeek-R1-Distill-Qwen-1.5B":"Qw1.5B",
    "DeepSeek-R1-Distill-Qwen-7B":"Qw7B",
    "DeepSeek-R1-Distill-Qwen-14B":"DsQw14B",
    }

################################################################################################################################################################################

args = argparse()
OUTDIR = args.out_dir
DATADIR = args.data_dir
BASE_PROMPT = args.base_prompt
PROMPT_TYPE = args.prompt_type

if not os.path.exists(OUTDIR):
    os.makedirs(OUTDIR)

################################################################################################################################################################################
for fn in sorted([dn for dn in next(os.walk(DATADIR))[2]]): 
    modelname = fn.split(".csv")[0]

    if "llama" in modelname.lower() or "gemma" in modelname.lower():
        continue

    raw_data = pd.read_csv(os.path.join(DATADIR, fn))

    prompts = [BASE_PROMPT + "\nProblem:" + matched_prob + "\nAnswer:" + ans + "\nProblem:" + prob + "\nAnswer:"
               for matched_prob, ans, prob in zip(raw_data["matched_problem"], raw_data["matched_answer"], raw_data["problem"])]
    raw_data["prompt"] = prompts

    raw_data.drop(columns=["matched_problem",
                           "matched_answer",
                        #    "matched_similarity"
                        ],
                             inplace=True)

    raw_data.to_csv(os.path.join(OUTDIR, f"math500-{MODEL_MAP[modelname]}.csv"), index=False)