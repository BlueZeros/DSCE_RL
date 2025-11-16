# NNODE=4
# # MODEL_PATH="/dnn_training_sys/users/longquan.lys/LLM/DeepSeek-R1-Distill-Qwen-1.5B"
# # MODEL_PATH="/dnn_training_sys/users/longquan.lys/LLM/deepseek-ai__DeepSeek-R1-Distill-Qwen-7B"
# MODEL_PATH="/dnn_training_sys/users/longquan.lys/LLM/Phi-4-mini-reasoning"
# python /dnn_training_sys/users/longquan.lys/RL/verl/multinode_verl_chunk_grpo.py \
#     --nnodes ${NNODE} \
#     --script "/dnn_training_sys/users/longquan.lys/RL/scripts/train/chunk_grpo_new.sh" \
#     --model_path ${MODEL_PATH} \
#     --exp_name "chunk_grpo_new_${NNODE}nnodes_phi4" \
#     --reward_func "invert"
# ==================================== Chunk GRPO Qwen-7B============================== #
NNODE=4
# MODEL_PATH="/dnn_training_sys/users/longquan.lys/LLM/DeepSeek-R1-Distill-Qwen-1.5B"
MODEL_PATH="/dnn_training_sys/users/longquan.lys/Qwen3-4B"
DATA_PATH="/dnn_training_sys/users/longquan.lys/RL/data/deepscaler_qwen3_4b/train.parquet"

python /dnn_training_sys/users/longquan.lys/RL/verl/multinode_verl_chunk_grpo.py \
    --nnodes ${NNODE} \
    --script "/dnn_training_sys/users/longquan.lys/RL/scripts/train/chunk_grpo_new.sh" \
    --model_path ${MODEL_PATH} \
    --data_path ${DATA_PATH} \
    --exp_name "chunk_grpo_new_${NNODE}nnodes_qwen3_4b" \
    --reward_func "invert" \
    --kappa_lr 0.2

# ==================================== Old Chunk GRPO ============================== #
# NNODE=8
# # MODEL_PATH="/dnn_training_sys/users/longquan.lys/LLM/DeepSeek-R1-Distill-Qwen-1.5B"
# MODEL_PATH="/dnn_training_sys/users/longquan.lys/LLM/deepseek-ai__DeepSeek-R1-Distill-Qwen-7B"

# python /dnn_training_sys/users/longquan.lys/RL/verl/multinode_verl_chunk_grpo.py \
#     --nnodes ${NNODE} \
#     --script "/dnn_training_sys/users/longquan.lys/RL/scripts/train/chunk_grpo.sh" \
#     --model_path ${MODEL_PATH} \
#     --exp_name "chunk_grpo_${NNODE}nnodes_qwen7b" \
#     --reward_func "invert"

# ==================================== Qwen 1.5B ============================== #

# NNODE=2
# MODEL_PATH="/dnn_training_sys/users/longquan.lys/LLM/DeepSeek-R1-Distill-Qwen-1.5B"

# python /dnn_training_sys/users/longquan.lys/RL/verl/multinode_verl_chunk_grpo.py \
#     --nnodes ${NNODE} \
#     --script "/dnn_training_sys/users/longquan.lys/RL/scripts/train/chunk_grpo.sh" \
#     --model_path ${MODEL_PATH} \
#     --exp_name "chunk_grpo_${NNODE}nnodes_qwen1.5b" \
#     --reward_func "constant"

# ==================================== DeepScaler Full ============================== #

# NNODE=2
# MODEL_PATH="/dnn_training_sys/users/longquan.lys/LLM/DeepSeek-R1-Distill-Qwen-1.5B"
# DATA_PATH="/dnn_training_sys/users/longquan.lys/RL/data/deepscaler/train.parquet"

# python /dnn_training_sys/users/longquan.lys/RL/verl/multinode_verl_chunk_grpo.py \
#     --nnodes ${NNODE} \
#     --script "/dnn_training_sys/users/longquan.lys/RL/scripts/train/chunk_grpo.sh" \
#     --model_path ${MODEL_PATH} \
#     --data_path ${DATA_PATH} \
#     --exp_name "chunk_grpo_${NNODE}nnodes_deepscaler_full_qwen1.5b" \
#     --reward_func "exp"