export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

cd ./model_scripts

DATASET_PATH="../../datasets/std_infer"
BASE_OUT_PATH="../../temp_outs/temp_outs_all_40k"
MAXGENTOKENS=40000


for exp_id in {1..3}
do
    for dataset in humaneval-budget1k humaneval-budget2k humaneval-budget3k;
    do
        for llm in deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B deepseek-ai/DeepSeek-R1-Distill-Qwen-7B deepseek-ai/DeepSeek-R1-Distill-Qwen-14B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B;
        do
            python run.py   --model_path "$llm" \
                            --data_path "${DATASET_PATH}/${dataset}.csv" \
                            --out_dir "${BASE_OUT_PATH}/exp_${exp_id}/" \
                            --energy_lib zeus \
                            --max_gen_tokens $MAXGENTOKENS \
                            --use_vllm \
                            --save_output
        done
    done

    for dataset in gpqaDiamond-budget2k gpqaDiamond-budget4k gpqaDiamond-budget6k;
    do
        for llm in deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B deepseek-ai/DeepSeek-R1-Distill-Qwen-7B deepseek-ai/DeepSeek-R1-Distill-Qwen-14B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-14B;
        do
            python run.py   --model_path "$llm" \
                            --data_path "${DATASET_PATH}/${dataset}.csv" \
                            --out_dir "${BASE_OUT_PATH}/exp_${exp_id}/" \
                            --energy_lib zeus \
                            --max_gen_tokens $MAXGENTOKENS \
                            --use_vllm \
                            --save_output
        done
    done
done

