#!/bin/bash
# ASRD on LLaDA-8B-Instruct / LLaDA-1.5-8B (main results, Table 1 and Table 6).
set -e

export HF_DATASETS_TRUST_REMOTE_CODE=true
BASE_OUTPUT_PATH="your output path"
MODEL_PATH="your llada path"
export CUDA_VISIBLE_DEVICES=0,3

# ---------------------------------------------------------------------------
# ASRD decoding hyper-parameters (paper Appendix A.1).
#   THRESHOLD     tau, unmasking threshold          {0.6, 0.7, 0.8}
#   ATC_SIZE      m, Anchor Tokens Cache capacity   {12, 16, 20}
#   ALPHA         mask-side guidance strength       [0.05, 0.2]
#   BETA          pending-side probe strength       [0.1, 0.4]
#   CONSISTENCY_K k, temporal-consistency window    2 (default)
#   BLOCK_LENGTH  semi-AR block size                32
# ---------------------------------------------------------------------------
THRESHOLD=0.7
ATC_SIZE=16
ALPHA=0.1
BETA=0.2
CONSISTENCY_K=2

length=512
BLOCK_LENGTH=32

ASRD_ARGS="block_length=${BLOCK_LENGTH},gen_length=${length},steps=${length}"
ASRD_ARGS="${ASRD_ARGS},threshold=${THRESHOLD},atc_size=${ATC_SIZE}"
ASRD_ARGS="${ASRD_ARGS},alpha=${ALPHA},beta=${BETA},consistency_k=${CONSISTENCY_K}"

task="humaneval"
OUTPUT_PATH="${BASE_OUTPUT_PATH}/${task}_${length}"
accelerate launch --num_processes=2 --main_process_port 12345 evaluation_script.py \
    -m dllm_eval \
    --model LLaDA_ASRD \
    --tasks "humaneval" \
    --batch_size 1 \
    --model_args "pretrained=${MODEL_PATH},assistant_prefix=<reasoning> " \
    --gen_kwargs "${ASRD_ARGS}" \
    --num_fewshot 0 \
    --output_path "${OUTPUT_PATH}" \
    --log_samples \
    --apply_chat_template \
    --fewshot_as_multiturn \
    --confirm_run_unsafe_code
python metrics/humaneval.py \
    --model_path "${MODEL_PATH}" \
    --res_path "${OUTPUT_PATH}"

task="mbpp"
OUTPUT_PATH="${BASE_OUTPUT_PATH}/${task}_${length}"
accelerate launch --num_processes=2 --main_process_port 12345 evaluation_script.py \
    -m dllm_eval \
    --model LLaDA_ASRD \
    --tasks "mbpp" \
    --batch_size 1 \
    --model_args "pretrained=${MODEL_PATH},assistant_prefix=<reasoning> " \
    --gen_kwargs "${ASRD_ARGS}" \
    --num_fewshot 0 \
    --output_path "${OUTPUT_PATH}" \
    --log_samples \
    --apply_chat_template \
    --fewshot_as_multiturn \
    --confirm_run_unsafe_code
python metrics/mbpp.py \
    --model_path "${MODEL_PATH}" \
    --res_path "${OUTPUT_PATH}"

task="gsm8k"
OUTPUT_PATH="${BASE_OUTPUT_PATH}/${task}_${length}"
accelerate launch --num_processes=2 --main_process_port 12345 evaluation_script.py \
    -m dllm_eval \
    --model LLaDA_ASRD \
    --tasks "gsm8k" \
    --batch_size 1 \
    --model_args "pretrained=${MODEL_PATH},assistant_prefix=<reasoning> " \
    --gen_kwargs "${ASRD_ARGS}" \
    --num_fewshot 0 \
    --output_path "${OUTPUT_PATH}" \
    --log_samples \
    --apply_chat_template \
    --fewshot_as_multiturn
python metrics/gsm8k.py \
    --model_path "${MODEL_PATH}" \
    --res_path "${OUTPUT_PATH}"

task="math500"
OUTPUT_PATH="${BASE_OUTPUT_PATH}/${task}_${length}"
accelerate launch --num_processes=2 --main_process_port 12345 evaluation_script.py \
    -m dllm_eval \
    --model LLaDA_ASRD \
    --tasks "math500" \
    --batch_size 1 \
    --model_args "pretrained=${MODEL_PATH},assistant_prefix=<reasoning> " \
    --gen_kwargs "${ASRD_ARGS}" \
    --num_fewshot 0 \
    --output_path "${OUTPUT_PATH}" \
    --log_samples \
    --apply_chat_template \
    --fewshot_as_multiturn
python metrics/math500.py \
    --model_path "${MODEL_PATH}" \
    --res_path "${OUTPUT_PATH}"
