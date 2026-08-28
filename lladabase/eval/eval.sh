#!/bin/bash
# ASRD on LLaDA-8B-Base (Appendix B.1, Table 6).
# Base models use the standard full-sequence diffusion sampling strategy
# (block_length == gen_length), see paper Appendix A.1.
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true
export CUDA_VISIBLE_DEVICES=0,1
model="your lladabase path"

# ---------------------------------------------------------------------------
# ASRD decoding hyper-parameters (paper Appendix A.1).
#   threshold     tau, unmasking threshold          {0.6, 0.7, 0.8}
#   atc_size      m, Anchor Tokens Cache capacity   {12, 16, 20}
#   alpha         mask-side guidance strength       [0.05, 0.2]
#   beta          pending-side probe strength       [0.1, 0.4]
#   consistency_k k, temporal-consistency window    2 (default)
# Set decoding=baseline for the standard decoder (the 1.0x row of Table 6).
# ---------------------------------------------------------------------------
ASRD_ARGS="decoding=asrd,threshold=0.7,atc_size=16,alpha=0.1,beta=0.2,consistency_k=2"
GEN_ARGS="gen_length=512,steps=512,block_length=512"

accelerate launch --num_processes=2 --main_process_port 12345 eval_llada.py --tasks humaneval --model llada_dist --confirm_run_unsafe_code --model_args model_path=${model},${GEN_ARGS},${ASRD_ARGS} --num_fewshot 0

accelerate launch --num_processes=2 --main_process_port 12345 eval_llada.py --tasks gsm8k --model llada_dist --model_args model_path=${model},${GEN_ARGS},${ASRD_ARGS} --num_fewshot 8

accelerate launch --num_processes=2 --main_process_port 12345 eval_llada.py --tasks math500 --model llada_dist --model_args model_path=${model},${GEN_ARGS},${ASRD_ARGS} --output_path "./results/math500" --num_fewshot 4

accelerate launch --num_processes=2 --main_process_port 12345 eval_llada.py --tasks mbpp --model llada_dist --confirm_run_unsafe_code --model_args model_path=${model},${GEN_ARGS},${ASRD_ARGS} --num_fewshot 3
