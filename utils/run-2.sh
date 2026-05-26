export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

cd ./model_scripts

DATASET_PATH="../../datasets/std_infer"
BASE_OUT_PATH="../../temp_outs/temp_outs_all_40k_batch"
MAXGENTOKENS=40000

for exp_id in 1
do
    for llm in deepseek-ai/DeepSeek-R1-Distill-Qwen-14B;
    do
        for bs in 16;
        do
            for dataset in math500-budget2k math500-budget2ksorted math500-budget3k math500-budget3ksorted;
            do
                python run_batched.py   --model_path "$llm" \
                                        --data_path "${DATASET_PATH}/${dataset}.csv" \
                                        --out_dir "${BASE_OUT_PATH}/bs_${bs}/exp_${exp_id}/" \
                                        --energy_lib zeus \
                                        --max_gen_tokens $MAXGENTOKENS \
                                        --bs $bs \
                                        --use_vllm \
                                        --save_output
            done
        done
    done
done

