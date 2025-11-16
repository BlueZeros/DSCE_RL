MODEL_PATH="/dnn_training_sys/users/longquan.lys/LLM/smart_split_1.5b_v2"

vllm serve ${MODEL_PATH} \
    --dtype auto \
    --max-model-len 32768  \
    --gpu-memory-utilization 0.7 \
    --data-parallel-size 8