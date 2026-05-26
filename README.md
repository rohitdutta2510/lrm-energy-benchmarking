# lrm-energy-benchmarking

Benchmarking the energy consumption, accuracy, and reasoning behavior of Large Reasoning Models (LRMs) across math, science, and code generation tasks. The pipeline prepares standardized inference inputs, runs models (via vLLM / Transformers) while measuring energy with Zeus or CodeCarbon, grades the outputs, and produces analysis plots.

## Repository layout

```
lrm-energy-benchmarking/
├── README.md
└── utils/
    ├── run-1.sh, run-2.sh        # End-to-end inference launchers (per-GPU sweeps)
    ├── generate_data.sh          # Builds the standardized inference datasets
    ├── eval.sh                   # Runs grading + averaging across experiments
    ├── data_scripts/             # Per-dataset prep (MATH500, AIME, GPQA, GSM8K, HumanEval)
    ├── data_prepare/             # In-context example preparation
    ├── model_scripts/            # Model inference with energy measurement
    ├── eval/                     # Graders, accuracy/energy aggregation, plotting
    ├── plot/                     # Standalone plotting scripts
    └── batchify/                 # BERT-based token / difficulty predictors for batching
```

## `utils/` top-level shell scripts

- **`generate_data.sh`** — Generates the standardized inference CSVs under `datasets/std_infer` by invoking the per-dataset scripts in `data_scripts/` with a chosen prompt template (`BASE`, `DET`, `BRIEF`, `EFF`, `STEP`, `BUDGET`, …).
- **`run-1.sh`, `run-2.sh`** — Sweep launchers that loop over experiments × datasets × models and call `model_scripts/run.py` with vLLM, a max-generation budget, and Zeus energy logging. Outputs land in `temp_outs/`.
- **`eval.sh`** — Runs `eval/eval.py` per experiment and dataset, then `eval/average.py` to average across runs. Writes graded results into `performance/`.

## `utils/data_scripts/`
Dataset preparation. Each script loads a benchmark, prepends the chosen prompt template, and emits a CSV consumed by the model runner.

- **`math500.py`** — Hugging Face `HuggingFaceH4/MATH-500`.
- **`math500_ic.py`** — MATH500 with in-context examples.
- **`math500_level_budget.py`** — MATH500 with per-difficulty-level token budgets.
- **`gsm8k.py`** — GSM8K test split.
- **`gpqa.py`** — GPQA Diamond.
- **`humaneval.py`** — HumanEval coding prompts.

## `utils/data_prepare/`
- **`incontext_short.py`** — Builds short in-context exemplar sets from prior experiment outputs (using `MODEL_MAP` to resolve checkpoints) for downstream few-shot evaluation.

## `utils/model_scripts/`
- **`run.py`** — Primary inference driver. Loads a model via vLLM (or HF Transformers), iterates over the prepared CSV, generates completions under a token budget, and measures energy with either [Zeus](https://github.com/ml-energy/zeus) (`--energy_lib zeus`) or [CodeCarbon](https://codecarbon.io/) (`--energy_lib cc`). Saves per-query outputs and energy metrics.
- **`run_batched.py`** — Batched variant that groups inputs (typically by predicted token-count class from `batchify/`) before generation, improving throughput for heterogeneous prompts.

## `utils/eval/`
Grading and aggregation.

- **`eval.py`** — Main evaluator. Dispatches to the right grader per dataset, extracts predicted answers, computes accuracy / token / energy stats, and optionally writes plots.
- **`average.py`** — Averages metrics across the 1–5 experiment repeats.
- **`eval_humaneval.py`** — HumanEval-specific evaluation (uses the OpenAI HumanEval harness).
- **`extract_humaneval_codes.py`** — Pulls code blocks out of model completions for grading.
- **`eval_math500_diff.py`** — Per-difficulty MATH500 analysis.
- **`plot_difficulty_scatter.py`** — Scatter of difficulty vs. metric.
- **`grader/`** — Dataset-specific grading modules:
  - `math500_grader/` — OpenAI's MATH grader + normalization.
  - `gsm8k_grader/`, `gpqa_grader/`, `aime_grader/` — Custom graders.
  - `human_eval/` — Vendored OpenAI HumanEval functional-correctness harness, plus `HumanEval.jsonl.gz`.
  - `answer_extractors.py` — Shared `\boxed{}` / final-answer extraction utilities.

## `utils/plot/`
Plotting scripts driven by `plot.sh`. Each consumes an `average_<dataset>.csv` from `performance/` and writes figures.

- **`plot_size_vs_power.py`**, **`plot_size_vs_energy.py`** — Model size vs. power/energy.
- **`plot_power_vs_accuracy.py`**, **`plot_energy_vs_accuracy.py`** — Cost-vs-quality trade-offs (`--style by-model` or `by-prompt`).
- **`plot_token_vs_erg.py`**, **`plot_batch_token_vs_energy.py`** — Tokens vs. energy.
- **`plot_think_vs_energy.py`**, **`plot_think_vs_output.py`** — Thinking-token (reasoning trace) effects.
- **`plot_tok_red_vs_ene_red.py`** — Token-reduction vs. energy-reduction comparisons across prompt strategies.

## `utils/batchify/`
Predicts the response length of a prompt so the runner can bin queries into compatible batches (reduces padding waste and idle GPU time).

- **`prep_train_data.py`**, **`prep_test_data.py`** — Build train/test splits from previous runs' `total_tokens` columns.
- **`bert_token_predictor.py`** — Trains a BERT regressor over (problem, subject, level) → `log1p(total_tokens)`.
- **`bert_level_predictor.py`**, **`bert_subject_predictor.py`** — Auxiliary classifiers for problem level / subject.
- **`qw_token_predictor.py`** — Qwen-based variant of the token predictor.
- **`pred_bert.py`** — Loads the trained checkpoint and assigns a predicted token-count class to each test row, then sorts the CSV for batched inference.

## Expected directory layout (outside this repo)

The shell scripts reference these sibling directories at the repo root:

- `datasets/std_infer/` — Standardized inference CSVs from `data_scripts/`.
- `temp_outs/` — Raw model generations + per-query energy logs.
- `performance/` — Graded results, averages, and plots.

## Typical workflow

1. `bash utils/generate_data.sh` — build prompt-conditioned CSVs.
2. `bash utils/run-1.sh` (and/or `run-2.sh`) — run model sweeps with energy measurement.
3. `bash utils/eval.sh` — grade and average across experiments.
4. `bash utils/plot/plot.sh` — render comparison plots.
