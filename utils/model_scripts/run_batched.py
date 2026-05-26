import os
import gc
import json
import torch
import pandas as pd
from tqdm.auto import tqdm
from datetime import datetime
from argparse import ArgumentParser
from zeus.monitor import ZeusMonitor
from vllm import LLM, SamplingParams
import torch.utils.data as data_utils
from codecarbon import OfflineEmissionsTracker
from transformers import AutoTokenizer, AutoModelForCausalLM

def argparse():
    parser = ArgumentParser()
    parser.add_argument("--model_path", type=str, default="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--out_dir", type=str, default= "../temp_outs/temp_outs_default/")
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--max_gen_tokens", type=int, default = None)
    parser.add_argument("--max_model_len", type=int, default = -1) # -1 or 'auto' -- automatically choose the maximum model length that fits in GPU memory.
    parser.add_argument('--gpt_reasoning_effort', type=str, choices=["low", "medium", "high"], default="medium")
    parser.add_argument('--energy_lib', type=str, choices=["zeus", "cc"], default="zeus")
    parser.add_argument('--use_vllm', action='store_true')
    parser.add_argument("--tensor_parallel_size", type=int, default = 1)
    parser.add_argument('--save_output', action='store_true')
    
    return parser.parse_args()

############################################################################################################

torch.cuda.empty_cache()
args = argparse()

MODEL_PATH = args.model_path
DATA_PATH = args.data_path
OUT_DIR_BASE = args.out_dir
BATCH_SIZE = args.bs
MAXGENTOKENS = args.max_gen_tokens
MAX_MODEL_LEN = args.max_model_len
USE_VLLM = args.use_vllm
REASONING_EFFORT = args.gpt_reasoning_effort
TENSOR_PARALLEL_SIZE = args.tensor_parallel_size
ENERGY_LIB = args.energy_lib
SAVE_OUTPUT = args.save_output
DEVICE = 'cuda:0'

print("\n")
print("#"*50)
print("#"*50)
print(args)
print("#"*50)

MODEL_NAME = MODEL_PATH[MODEL_PATH.rindex('/')+1:]
DATA_NAME = DATA_PATH[DATA_PATH.rindex('/')+1:DATA_PATH.rindex('.')]
if "gpt-oss" in MODEL_PATH.lower():
    OUT_DIR = os.path.join(OUT_DIR_BASE, '%s_%s-%s'%(DATA_NAME, MODEL_NAME, REASONING_EFFORT))
else:
    OUT_DIR = os.path.join(OUT_DIR_BASE, '%s_%s'%(DATA_NAME, MODEL_NAME))

if not os.path.exists(OUT_DIR):
    os.makedirs(OUT_DIR)

DEVICE = 'cuda:0'
TRACK_GPU = os.environ['CUDA_VISIBLE_DEVICES'] if 'CUDA_VISIBLE_DEVICES' in os.environ else DEVICE[-1]

############################################################################################################

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

if USE_VLLM:
    model = LLM(
            model = MODEL_PATH,                                 
            dtype = torch.bfloat16,                             
            gpu_memory_utilization = 0.95,
            tensor_parallel_size = TENSOR_PARALLEL_SIZE,
            max_model_len=MAX_MODEL_LEN
        )
    
    sampling_params = SamplingParams(
        temperature=0.6,
        top_p=1.0,
        top_k=-1,
        max_tokens=MAXGENTOKENS
    )
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, 
                                                 device_map = DEVICE,
                                                 dtype=torch.bfloat16,
                                                 trust_remote_code=True
                                                )

    tokenizer.padding_side = "left"
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id
    model.eval()

############################################################################################################

rawdata = pd.read_csv(DATA_PATH).prompt
# rawdata = rawdata.sort_values(key = lambda col: col.apply(len))
rawdata = rawdata.values.tolist()

if "gpt-oss" in MODEL_PATH.lower():
    rawdata = [tokenizer.apply_chat_template([{"role": "user", "content": str(prompt)}], 
                                             tokenize=False, 
                                             add_generation_prompt=True, 
                                             reasoning_effort=REASONING_EFFORT) for prompt in rawdata]
    
elif "qwen3" in MODEL_PATH.lower():
    rawdata = [tokenizer.apply_chat_template([{"role": "user", "content": str(prompt)}], 
                                             tokenize=False, 
                                             add_generation_prompt=True, 
                                             enable_thinking=True) for prompt in rawdata]
    
else:
    rawdata = [tokenizer.apply_chat_template([{"role": "user", "content": str(prompt)}], 
                                             tokenize=False, 
                                             add_generation_prompt=True) for prompt in rawdata]
# rawdata = rawdata[:10]

############################################################################################################
def batch_iterator(items, batch_size):
    for start_idx in range(0, len(items), batch_size):
        yield start_idx // batch_size, items[start_idx:start_idx + batch_size]

############################################################################################################

try:
    if USE_VLLM:
        generations = []
        batch_energy_records = []

        monitor = None
        if ENERGY_LIB == "zeus":
            monitor = ZeusMonitor(gpu_indices=[0], log_file=os.path.join(OUT_DIR, "energy.csv"))

        total_batches = (len(rawdata) + BATCH_SIZE - 1) // BATCH_SIZE
        for batch_idx, batch in tqdm(batch_iterator(rawdata, BATCH_SIZE), total=total_batches, ncols=50):
            batch_name = f"batch_{batch_idx:04d}"

            if ENERGY_LIB == "zeus":
                monitor.begin_window(batch_name)
                outputs = model.generate(batch, sampling_params)
                energy = monitor.end_window(batch_name)

            elif ENERGY_LIB == "cc":
                tracker2 = OfflineEmissionsTracker(
                    project_name=f"{MODEL_NAME}_{batch_name}",
                    country_iso_code="IND",
                    log_level="error",
                    tracking_mode="process",
                    output_dir=OUT_DIR,
                    measure_power_secs=1,
                    gpu_ids=TRACK_GPU,
                )
                tracker2.start()
                outputs = model.generate(batch, sampling_params)
                energy = tracker2.stop()

            batch_generations = [op.outputs[0].text for op in outputs]
            generations.extend(batch_generations)
            batch_energy_records.append({
                "batch_idx": batch_idx,
                "batch_size": len(batch),
                "energy": energy,
                "batch_name": batch_name,
                "energy_lib": ENERGY_LIB,
            })

            gc.collect()
            torch.cuda.empty_cache()

        pd.DataFrame(batch_energy_records).to_csv(os.path.join(OUT_DIR, "batch_energy.csv"), index=False)
        
    else:
        generations = []
        data_loader = data_utils.DataLoader(rawdata, batch_size=BATCH_SIZE)
        for idx, batch in enumerate(tqdm(data_loader, ncols = 50)):
            batchdata = tokenizer(batch, return_tensors="pt", padding = True, truncation =  True)
            inp = batchdata.input_ids.to(DEVICE)
            attn = batchdata.attention_mask.to(DEVICE)

            # generation_kwargs = {
            #     "attention_mask": attn,
            #     "temperature": 0.6,
            #     "pad_token_id": tokenizer.pad_token_id,
            #     "eos_token_id": tokenizer.eos_token_id,
            # }
            # if MAXGENTOKENS is not None:
            #     generation_kwargs["max_new_tokens"] = MAXGENTOKENS

            # outputs = model.generate(inp, **generation_kwargs)

            outputs = model.generate(   inp, 
                                        attention_mask=attn, 
                                        max_new_tokens=MAXGENTOKENS, 
                                        temperature = 0.6,
                                        pad_token_id=tokenizer.pad_token_id, 
                                        eos_token_id=tokenizer.eos_token_id
                                    ) 
            generations.extend(outputs)

            gc.collect()
            torch.cuda.empty_cache()

except Exception as e:
    print("ERROR:", e)
    raise e

############################################################################################################

if SAVE_OUTPUT:
    if USE_VLLM:
        with open(os.path.join(OUT_DIR, "output_vllm.json"), 'w', encoding ='utf8') as fo:
            json.dump([generations], fo, indent = 4, ensure_ascii=False)
    else:
        with open(os.path.join(OUT_DIR, "output_hf.json"), 'w', encoding ='utf8') as fo:
            json.dump([tokenizer.batch_decode(generations, skip_special_tokens=True)], fo, indent = 4, ensure_ascii=False)