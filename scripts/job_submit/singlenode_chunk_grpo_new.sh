#!/usr/bin/env bash
MODEL_PATH="/dnn_training_sys/users/longquan.lys/Qwen3-4B"
TRAIN_FILE="/dnn_training_sys/users/longquan.lys/RL/data/deepscaler_qwen3_4b/train.parquet"
# MODEL_PATH="/dnn_training_sys/users/longquan.lys/LLM/DeepSeek-R1-Distill-Qwen-1.5B"
# TRAIN_FILE="/dnn_training_sys/users/longquan.lys/RL/data/deepscaler_7b/train.parquet"
exp_name=test
reward_func="invert"

if [[ "${MODEL_PATH,,}" =~ "1.5b" || "${MODEL_PATH,,}" =~ "4b" ]]; then
    VLLM_TP=1
else
    VLLM_TP=2
fi
echo "Tensor parallel size: $VLLM_TP"

cd /dnn_training_sys/users/longquan.lys/RL

project_name='CHUNK_REWARD_GRPO'

# export GEN_RM_CONFIG_PATH=/personal/verl_configs/healthbench_rm.yaml
# export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# export HYDRA_FULL_ERROR=1

# Ray
# RAY_ADDRESS=${RAY_ADDRESS:-"http://localhost:8265"}
# WORKING_DIR="/dnn_training_sys/users/longquan.lys/RL/verl"
# RUNTIME_ENV=${RUNTIME_ENV:-"${WORKING_DIR}/verl/trainer/runtime_env.yaml"}
NNODES=${NNODES:-1}

# Paths
# MODEL_PATH="/dnn_training_sys/users/longquan.lys/LLM/deepseek-ai__DeepSeek-R1-Distill-Qwen-7B"
CKPTS_DIR="/dnn_training_sys/users/longquan.lys/RL/ckpt/${project_name}/${exp_name}"

# deepscaler_7b_train_path=/dnn_training_sys/users/longquan.lys/RL/data/deepscaler_7b/train.parquet
olympiad_test_path=/dnn_training_sys/users/longquan.lys/RL/data/olympiad_bench/test.parquet
aime2024_test_path=/dnn_training_sys/users/longquan.lys/RL/data/aime2024/test.parquet
aime2025_test_path=/dnn_training_sys/users/longquan.lys/RL/data/aime2025/test.parquet
amc23_test_path=/dnn_training_sys/users/longquan.lys/RL/data/amc23/test.parquet
# TRAIN_FILE=
TEST_FILE="['$amc23_test_path', '$aime2024_test_path', '$aime2025_test_path']"

export TENSORBOARD_DIR="/dnn_training_sys/users/longquan.lys/RL/tensorboard_log/${project_name}/${exp_name}"
# mkdir -p ${TENSORBOARD_DIR}

echo "Detecting 'TENSORBOARD_DIR' in envs variables..."
python -c "import os;print(os.environ.get('TENSORBOARD_DIR'))"

python3 -m src.main_chunk_grpo \
    algorithm.adv_estimator=grpo_proc_length \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$TEST_FILE" \
    data.train_batch_size=$((128)) \
    data.max_prompt_length=1024 \
    data.max_response_length=16384 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.actor.optim.lr=2e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.temperature=0.6 \
    actor_rollout_ref.rollout.top_p=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${VLLM_TP} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=16 \
    actor_rollout_ref.rollout.max_num_batched_tokens=128000 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.n=16 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger=['console','tensorboard'] \
    +trainer.rollout_data_dir=${CKPTS_DIR}/rollout \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.default_local_dir="${CKPTS_DIR}" \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=${NNODES} \
    trainer.save_freq=5 \
    trainer.test_freq=5 \
    trainer.total_epochs=2 \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.max_critic_ckpt_to_keep=1 \
    algorithm.filter_groups.enable=True \
    algorithm.filter_groups.max_num_gen_batches=10 \
    algorithm.filter_groups.enable_kappa=True \
    algorithm.filter_groups.kappa_lr=0.2 \
    reward_model.reward_kwargs.chunk_config.reward_func=${reward_func} \
    +data.gen_batch_size=256 2>&1 | tee /dnn_training_sys/users/longquan.lys/RL/logs/${exp_name}.log
