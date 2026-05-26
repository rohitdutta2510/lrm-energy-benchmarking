
cd ./data_scripts

OUT_PATH="../../datasets/std_infer"

###############################################################################################################################################################

BASE_PROMPT=$'You will be given a problem. Please reason step by step, and put your final answer within \\boxed{{}}.\n\n'

DET_PROMPT=$"""
You will be given a problem. Please reason step by step.
Solve the problem and provide a detailed thought process.
Put your final answer within \\boxed{{}}.\n\n
"""

BRIEF_PROMPT=$"""
You will be given a problem. Please reason step by step.
Solve the problem and provide as brief a thought process as possible.
Put your final answer within \\boxed{{}}.\n\n
"""

EFF_PROMPT=$"""
You will be given a problem. Please reason step by step.

First extract only information relevant to solving the task. Ignore irrelevant or redundant tokens.
Then reason step-by-step using only the selected information. Keep reasoning minimal but sufficient for correctness.

Put your final answer within \\boxed{{}}.\n\n
"""

STEP_PROMPT=$"""
You will be given a problem. Please reason step by step. List your steps (e.g. 'Step 1', 'Step 2', ...). Use at most 5 steps.
Put your final answer within \\boxed{{}}.\n\n
"""

BUDGET_PROMPT=$"""
You will be given a problem. Please reason step by step, use less than 1000 tokens and put your final answer within \\boxed{{}}.\n\n
"""

###############################################################################################################################################################

GPQA_BASE_PROMPT=$'Please reason step by step, and put your final answer within \\boxed{{}}.\n\n'

GPQA_BRIEF_PROMPT=$"""
Please reason step by step. 
Solve the problem and provide as brief a thought process as possible
Put your final answer within \\boxed{{}}.\n\n
"""

GPQA_EFF_PROMPT=$"""
Please reason step by step.

First extract only information relevant to solving the task. Ignore irrelevant or redundant tokens.
Then reason step-by-step using only the selected information. Keep reasoning minimal but sufficient for correctness.

Put your final answer within \\boxed{{}}.\n\n
"""

GPQA_BUDGET_PROMPT=$'Please reason step by step, use less than 6000 tokens and put your final answer within \\boxed{{}}.\n\n'
###############################################################################################################################################################

HUMANEVAL_BASE_PROMPT=$"Complete the following python code:\n"

HUMANEVAL_BRIEF_PROMPT=$"""
Solve the problem and provide as brief a thought process as possible.
Complete the following python code:\n
"""

HUMANEVAL_EFF_PROMPT=$"""
First extract only information relevant to solving the task. Ignore irrelevant or redundant tokens.
Then reason step-by-step using only the selected information. Keep reasoning minimal but sufficient for correctness.

Complete the following python code:\n
"""

HUMANEVAL_BUDGET_PROMPT=$"Use less than 3000 tokens and complete the following python code:\n"

###############################################################################################################################################################
PROMPT_TYPE="budget3k"

# python math500.py --base_prompt "$BUDGET_PROMPT" \
#                   --prompt_type "$PROMPT_TYPE" \
#                   --out_dir "$OUT_PATH"

# python gsm8k.py --base_prompt "$BUDGET_PROMPT" \
#                 --prompt_typ  "$PROMPT_TYPE" \
#                 --out_dir "$OUT_PATH"

# python aime25.py --base_prompt "$BUDGET_PROMPT" \
#                  --prompt_type "$PROMPT_TYPE" \
#                  --out_dir "$OUT_PATH"

# python aime24.py --base_prompt "$EFF_PROMPT" \
#                  --prompt_type "$PROMPT_TYPE" \
#                  --out_dir "$OUT_PATH"

# python gpqa.py --base_prompt "$GPQA_BUDGET_PROMPT" \
#                  --prompt_type "$PROMPT_TYPE" \
#                  --out_dir "$OUT_PATH"

python humaneval.py --base_prompt "$HUMANEVAL_BUDGET_PROMPT" \
                    --prompt_type "$PROMPT_TYPE" \
                    --out_dir "$OUT_PATH"

















#########################################################################################################################################

# EFF_PROMPT=$"""
# You are an efficiency-focused reasoning model.

# First extract only information relevant to solving the task.
# Ignore irrelevant or redundant tokens.

# Then reason step-by-step using only the selected information.
# Keep reasoning minimal but sufficient for correctness.

# Finally provide the answer in the form: \\boxed{{answer}}

# Task:
# """

# DET_PROMPT=$"""
# You are a helpful mathematical assistant.

# Solve the following math problem and provide a detailed thought process.
# Finally provide the answer in the form: 
# \\boxed{{answer}}

# Problem:
# """

# DET_PROMPT=$"""
# You are a helpful mathematical assistant.

# Solve the following math problem and provide a detailed thought process.
# Finally provide the answer in the form: 

# \\boxed{{answer}}

# Problem:
# """

# BRIEF_PROMPT=$"""
# You are a helpful mathematical assistant.

# Solve the following math problem and provide as brief a thought process as possible.
# Finally provide the answer in the form: 

# \\boxed{{answer}}

# Problem:
# """



