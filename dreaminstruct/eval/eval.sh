#!/bin/bash
# ASRD on Dream-7B-Instruct (main results, Table 1).
export CUDA_VISIBLE_DEVICES=2,3
model="your dream path"
export HF_DATASETS_TRUST_REMOTE_CODE=true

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
#   block_length  semi-AR block size                32
# Set decoding=baseline for Dream's original decoder (the 1.0x row of Table 1).
# ---------------------------------------------------------------------------
ASRD_ARGS="decoding=asrd,block_length=32,threshold=0.7,atc_size=16"
ASRD_ARGS="${ASRD_ARGS},alpha=0.1,beta=0.2,consistency_k=2"
BASE_ARGS="pretrained=${model},trust_remote_code=True,max_new_tokens=512,diffusion_steps=512,dtype=bfloat16,alg=entropy"

HF_ALLOW_CODE_EVAL=1 PYTHONPATH=. accelerate launch --num_processes=2 --main_process_port 12334 -m lm_eval \
    --model diffllm \
    --model_args "${BASE_ARGS},${ASRD_ARGS}" \
    --tasks humaneval_instruct \
    --device cuda \
    --batch_size 1 \
    --num_fewshot 0 \
    --output_path output_reproduce/humaneval \
    --log_samples --confirm_run_unsafe_code \
    --apply_chat_template

PYTHONPATH=. accelerate launch --num_processes=2 --main_process_port 12334 -m lm_eval \
    --model diffllm \
    --model_args "${BASE_ARGS},${ASRD_ARGS}" \
    --tasks gsm8k_cot \
    --device cuda \
    --batch_size 1 \
    --num_fewshot 0 \
    --output_path output_reproduce/gsm8k \
    --log_samples --confirm_run_unsafe_code \
    --apply_chat_template

PYTHONPATH=. accelerate launch --num_processes=2 --main_process_port 12334 -m lm_eval \
    --model diffllm \
    --model_args "${BASE_ARGS},top_p=0.9,${ASRD_ARGS}" \
    --tasks math500 \
    --device cuda \
    --batch_size 1 \
    --num_fewshot 0 \
    --output_path ./output_reproduce/math \
    --log_samples --confirm_run_unsafe_code \
    --apply_chat_template
python metrics/math500.py \
    --model_path "${model}" \
    --res_path output_reproduce/math

HF_ALLOW_CODE_EVAL=1 PYTHONPATH=. accelerate launch --num_processes=2 --main_process_port 12334 -m lm_eval \
    --model diffllm \
    --model_args "${BASE_ARGS},top_p=0.9,${ASRD_ARGS}" \
    --tasks mbpp_instruct \
    --device cuda \
    --batch_size 1 \
    --num_fewshot 0 \
    --output_path output_reproduce/mbpp \
    --log_samples --confirm_run_unsafe_code \
    --apply_chat_template
