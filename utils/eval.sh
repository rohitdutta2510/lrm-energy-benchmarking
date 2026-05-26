cd ./eval

DATA_PATH="../../datasets/std_infer"
BASE_RES_PATH="../../temp_outs/temp_outs_all_40k/"
BASE_OUT_PATH="../../performance/performance_all_40k_1/"

# for ds in math500 aime25 gpqaDiamond gsm8kTest;
for ds in gpqaDiamond;
do
    for exp_id in {1..5}
    do
        python eval.py  --data_dir "$DATA_PATH"\
                        --res_dir "${BASE_RES_PATH}/exp_${exp_id}/"\
                        --out_dir "${BASE_OUT_PATH}/exp_${exp_id}/"\
                        --dataset "$ds"\
                        --generate_plots
    done
    
    python average.py --dataset "${ds}" \
                      --res_dir "${BASE_OUT_PATH}/" \
                      --out_dir "${BASE_OUT_PATH}/"
done

# export TOKENIZERS_PARALLELISM=false

# for exp_id in {1..5}
# do
#     python eval_humaneval.py   --res_dir "${BASE_RES_PATH}/exp_${exp_id}/"  \
#                                 --out_dir "${BASE_OUT_PATH}/exp_${exp_id}/" \
#                                 --generate_plots
# done

# python average.py --dataset humaneval \
#                   --res_dir "${BASE_OUT_PATH}/" \
#                   --out_dir "${BASE_OUT_PATH}/"


# python average.py --dataset "${ds}" \
#                       --res_dir "${BASE_OUT_PATH}/" \
#                       --out_dir "${BASE_OUT_PATH}/"

# for ds in aime25 math500;
# do
#     python eval.py  --data_dir "$DATA_PATH"\
#                     --res_dir "${BASE_RES_PATH}/"\
#                     --out_dir "${BASE_OUT_PATH}/"\
#                     --dataset "$ds"\
#                     --generate_plots
# done


# for ds in math500;
# do
#     python eval_math_diff.py  --data_dir "$DATA_PATH"\
#                                  --res_dir "$RES_PATH"\
#                                  --out_dir "$OUT_PATH"
# done

# for ds in math500;
# do
#     python emb_sim.py  --data_dir "$DATA_PATH"\
#                         --res_dir "$RES_PATH"\
#                         --out_dir "$OUT_PATH"
# done


