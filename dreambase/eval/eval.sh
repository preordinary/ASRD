#!/bin/bash
# ASRD on Dream-Base-7B (Appendix B.1, Table 6).
# Base models use the standard full-sequence diffusion sampling strategy, so
# block_length is left unset and defaults to the whole generated span.
export HF_ALLOW_CODE_EVAL=1
export CUDA_VISIBLE_DEVICES=2,3
model="your dream path"

# ---------------------------------------------------------------------------
# Before running: copy need2copy/{modeling_dream.py,generation_utils_asrd.py,
# asrd_decoding.py} into the Dream checkpoint directory.
#
# ASRD decoding hyper-parameters (paper Appendix A.1).
#   threshold     tau, unmasking threshold          {0.6, 0.7, 0.8}
#   atc_size      m, Anchor Tokens Cache capacity   {12, 16, 20}
#   alpha         mask-side guidance strength       [0.05, 0.2]
#   beta          pending-side probe strength       [0.1, 0.4]
#   consistency_k k, temporal-consistency window    2 (default)
# Set decoding=baseline for Dream's original decoder (the 1.0x row of Table 6).
# ---------------------------------------------------------------------------
ASRD_ARGS="decoding=asrd,threshold=0.7,atc_size=16,alpha=0.1,beta=0.2,consistency_k=2"

tasks="gsm8k_cot mbpp math500"
nshots="8 3 8"
lengths="512 512 512"
read -ra TASKS_ARRAY <<< "$tasks"
read -ra NSHOTS_ARRAY <<< "$nshots"
read -ra LENGTH_ARRAY <<< "$lengths"

HF_ALLOW_CODE_EVAL=1 accelerate launch --num_processes=2 --main_process_port 12347 eval.py --model dream \
    --model_args pretrained=${model},max_new_tokens=512,diffusion_steps=512,add_bos_token=true,escape_until=true,${ASRD_ARGS} \
    --tasks humaneval \
    --num_fewshot 0 \
    --batch_size 1 \
    --output_path evals_results/humaneval-ns0 \
    --log_samples \
    --confirm_run_unsafe_code
# ## NOTICE: use postprocess for humaneval
# python postprocess_code.py {the samples_xxx.jsonl file under output_path}

for i in "${!TASKS_ARRAY[@]}"; do
    output_path=evals_results/${TASKS_ARRAY[$i]}-ns${NSHOTS_ARRAY[$i]}
    echo "Task: ${TASKS_ARRAY[$i]}, Shots: ${NSHOTS_ARRAY[$i]}; Output: $output_path"
    HF_ALLOW_CODE_EVAL=1 accelerate launch --num_processes=2 --main_process_port 12343 eval.py --model dream \
        --model_args pretrained=${model},max_new_tokens=${LENGTH_ARRAY[$i]},diffusion_steps=${LENGTH_ARRAY[$i]},add_bos_token=true,${ASRD_ARGS} \
        --tasks ${TASKS_ARRAY[$i]} \
        --num_fewshot ${NSHOTS_ARRAY[$i]} \
        --batch_size 1 \
        --output_path $output_path \
        --log_samples \
        --confirm_run_unsafe_code
done
