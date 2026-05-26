import os
import re
import json
import numpy as np
import pandas as pd
import seaborn as sns
from statistics import median
from datetime import timedelta
import matplotlib.pyplot as plt
from argparse import ArgumentParser
from transformers import AutoTokenizer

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
    parser.add_argument("--res_dir", type=str, default="../../performance/performance_all_40k/")
    parser.add_argument("--out_dir", type=str, default="../../performance/performance_all_40k/")
    parser.add_argument('--dataset', type=str, choices=["aime25", "aime24", "gsm8k", "gsm8kTest", "math500", "gpqa", "gpqaDiamond", "humaneval"])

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
os.makedirs(OUTDIR, exist_ok=True)

###########################################################################################################################################

def parse_time_to_seconds(time_str):
    """Convert H:MM:SS or MM:SS string to total seconds."""
    try:
        parts = str(time_str).strip().split(':')
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
        elif len(parts) == 2:
            return int(parts[0]) * 60 + int(parts[1])
    except (ValueError, AttributeError):
        return np.nan
    return np.nan

###########################################################################################################################################

def average(ds):
    csv_paths = []
    for dn in sorted([dn for dn in next(os.walk(RESDIR))[1]]):
        if "exp" not in dn:
            continue
        csv_path = os.path.join(RESDIR, dn, f"{ds}.csv")
        if os.path.isfile(csv_path):
            csv_paths.append(csv_path)
            print(f"Found: {csv_path}")
        else:
            print(f"Missing: {csv_path}")

    if not csv_paths:
        print(f"No CSV files found for dataset '{ds}' inside subdirectories of {RESDIR}")
        return None

    dfs = []
    key_cols = ["model", "prompt_type"]
    for path in csv_paths:
        df = pd.read_csv(path)
        missing_keys = [col for col in key_cols if col not in df.columns]
        if missing_keys:
            print(f"Skipping (missing columns {missing_keys}): {path}")
            continue
        if 'time (mm:ss)' in df.columns:
            df['time_seconds'] = df['time (mm:ss)'].apply(parse_time_to_seconds)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            print(f"Skipping (no numeric columns): {path}")
            continue
        dfs.append(df[key_cols + numeric_cols])

    if not dfs:
        print("No numeric data available to average.")
        return None

    merged_df = pd.concat(dfs, ignore_index=True)
    avg_df = merged_df.groupby(key_cols, as_index=False).mean(numeric_only=True)
    numeric_cols = avg_df.select_dtypes(include=[np.number]).columns
    avg_df[numeric_cols] = avg_df[numeric_cols].round(1)
    
    # out_path = os.path.join(OUTDIR, f"average_{ds}.csv")
    # avg_df.to_csv(out_path, index=False)
    # print(f"Saved average CSV to: {out_path}")
    return avg_df
        
###########################################################################################################################################

def add_percentage_change_columns(df):
    """Add percentage change columns for 'avg_total_op' and 'gpu_energy (Wh)'
    compared to baseline. Baseline rows get 0."""
    
    cols_to_compare = ['avg_total_op', 'gpu_energy (Wh)']
    
    for col in cols_to_compare:
        df[f'{col}_pct_change'] = 0.0
    
    for model in df['model'].unique():
        baseline_mask = (df['model'] == model) & (df['prompt_type'] == 'baseline')
        baseline_row = df[baseline_mask]
        
        if baseline_row.empty:
            continue
        
        for col in cols_to_compare:
            baseline_val = baseline_row[col].values[0]
            
            for prompt_type in ['brief', 'eff', 'budget10k', 'budget9k', 'budget8k', 'budget5k', 
                                'budget3k', 'budget2k', 'budget1k', 'budget0.5k', 'budget1k', 'budget1.5k',
                                'incontext', 'incontextsim', 'lvlbudget', 'bertsorted', 'step']:
                variant_mask = (df['model'] == model) & (df['prompt_type'] == prompt_type)
                if df[variant_mask].empty or baseline_val == 0:
                    continue
                
                variant_val = df.loc[variant_mask, col].values[0]
                pct_change = round(((variant_val - baseline_val) / baseline_val) * 100, 2)
                df.loc[variant_mask, f'{col}_pct_change'] = pct_change
        
    
    return df

###########################################################################################################################################

if __name__ == "__main__":
    
    avg_df = average(DATASET)

    avg_df['power (W)'] = (avg_df['gpu_energy (Wh)'] * 3600 / avg_df['time_seconds']).round(1)

    # Add percentage change columns (baseline=0, brief/eff=change vs baseline)
    avg_df = add_percentage_change_columns(avg_df)

    out_path = os.path.join(OUTDIR, f"average_{DATASET}.csv")
    avg_df.to_csv(out_path, index=False)
    print(f"Saved average CSV to: {out_path}")
    
    
