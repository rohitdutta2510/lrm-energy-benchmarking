# python prep_data.py --csv ../../datasets/std_infer/math-baseline.csv  --json ../../temp_outs/temp_outs_all_40k_train/exp_1/math-baseline_DeepSeek-R1-Distill-Qwen-1.5B/output_vllm.json  --model_path deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --out math-baseline-tokens.csv

import json
import os
from argparse import ArgumentParser

import pandas as pd
from transformers import AutoTokenizer


def parse_args():
	parser = ArgumentParser()
	parser.add_argument("--csv", type=str, required=True, help="Input CSV with problem metadata")
	parser.add_argument("--json", type=str, required=True, help="JSON file with model outputs")
	parser.add_argument("--model_path", type=str, required=True, help="Hugging Face model path or local tokenizer path")
	parser.add_argument("--out", type=str, default=None, help="Output CSV path")
	return parser.parse_args()


def load_outputs(json_path):
	with open(json_path, "r", encoding="utf-8") as fp:
		data = json.load(fp)

	if isinstance(data, list) and data and isinstance(data[0], list):
		return data[0]
	if isinstance(data, list):
		return data
	raise ValueError("Unsupported output_vllm.json format: expected a list of outputs")


def main():
	args = parse_args()

	df = pd.read_csv(args.csv)
	outputs = load_outputs(args.json)

	if len(df) != len(outputs):
		raise ValueError(f"Row mismatch: CSV has {len(df)} rows but JSON has {len(outputs)} outputs")

	tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

	total_tokens = pd.Series(
		[len(tokenizer.encode(str(output), add_special_tokens=False)) for output in outputs]
	)
	token_class_bins = pd.qcut(total_tokens, q=5, duplicates="drop", precision=0)
	token_class = token_class_bins.astype(str)
	token_class_id = token_class_bins.cat.codes + 1  # 1-indexed

	result = pd.DataFrame(
		{
			"problem": df["problem"],
			"prompt": df["prompt"],
			"subject": df["subject"],
			"level": df["level"],
			"answer": df["answer"],
			"total_tokens": total_tokens,
			"token_class_id": token_class_id,
			"token_class": token_class,
		}
	)
	result = result[result["level"] != "?"].copy()
	result["level"] = result["level"].astype(int)

	if args.out is None:
		base, _ = os.path.splitext(args.csv)
		args.out = f"{base}_with_tokens.csv"

	result.to_csv(args.out, index=False)


if __name__ == "__main__":
	main()
