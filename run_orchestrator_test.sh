#!/bin/bash
#SBATCH --job-name=verl-orchestrator-test
#SBATCH --partition=h200
#SBATCH --qos=h200_lowest
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=/storage/home/vivc/code/verl/logs/verl-orchestrator-test-%j.log
#SBATCH --error=/storage/home/vivc/code/verl/logs/verl-orchestrator-test-%j.log

set -euxo pipefail

# ── Paths ──
VERL_DIR=/storage/home/vivc/code/verl
VENV_DIR=/storage/home/vivc/verl-venv
MODEL_PATH=/checkpoint/scientific-reasoning/models/qwen3-8b
TRAIN_FILE=/checkpoint/scientific-reasoning/datasets/gsm8k/train.parquet
TEST_FILE=/checkpoint/scientific-reasoning/datasets/gsm8k/test.parquet

cd "${VERL_DIR}"
mkdir -p logs

echo "=== Node: $(hostname) ==="
echo "=== Date: $(date) ==="
nvidia-smi

# ── Activate venv ──
echo "=== Activating venv ==="
source "${VENV_DIR}/bin/activate"
echo "Python: $(which python3) — $(python3 --version)"

# ── Unset proxy vars that may interfere on compute nodes ──
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY 2>/dev/null || true

# ── Verify imports ──
echo "=== Verifying imports ==="
python3 -c "
import verl
import torch
import vllm
import flash_attn
import transformers
print(f'verl OK')
print(f'torch {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}, Device: {torch.cuda.get_device_name(0)}')
print(f'vllm {vllm.__version__}')
print(f'flash_attn {flash_attn.__version__}')
print(f'transformers {transformers.__version__}')
from verl.experimental.agent_loop import OrchestratorAgentLoop
print(f'OrchestratorAgentLoop imported OK')
from verl.trainer.ppo.hierarchical_grpo import compute_hierarchical_grpo_advantage
print(f'compute_hierarchical_grpo_advantage imported OK')
print('All imports OK')
"

# ── Verify / preprocess GSM8K dataset ──
echo "=== Checking GSM8K dataset ==="
DATASET_OK=$(python3 -c "
import pyarrow.parquet as pq
ok = True
for split, path in [('train', '${TRAIN_FILE}'), ('test', '${TEST_FILE}')]:
    t = pq.read_table(path)
    cols = t.column_names
    print(f'{split}: {len(t)} rows, columns: {cols}')
    if 'prompt' not in cols or 'reward_model' not in cols:
        ok = False
        print(f'{split}: MISSING required columns')
    else:
        print(f'{split}: schema OK')
if ok:
    print('DATASET_OK')
" 2>&1)
echo "${DATASET_OK}"

if echo "${DATASET_OK}" | grep -q "DATASET_OK"; then
    echo "Dataset verification passed"
else
    echo "Dataset not in verl format, preprocessing..."
    python3 examples/data_preprocess/gsm8k.py \
        --local_save_dir /checkpoint/scientific-reasoning/datasets/gsm8k
fi

# ── Launch hierarchical GRPO orchestrator test ──
echo "=== Launching orchestrator smoke test ==="
echo "Model: ${MODEL_PATH}"
echo "Train: ${TRAIN_FILE}"
echo "Test: ${TEST_FILE}"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=hierarchical_grpo \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE}" \
    data.train_batch_size=128 \
    data.max_prompt_length=512 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.rollout.agent.default_agent_loop=orchestrator_agent \
    actor_rollout_ref.rollout.multi_turn.enable=true \
    actor_rollout_ref.rollout.multi_turn.num_agents_per_task=2 \
    actor_rollout_ref.rollout.multi_turn.max_subtasks=2 \
    actor_rollout_ref.rollout.multi_turn.max_subagent_response_length=256 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='[console,tensorboard]' \
    trainer.project_name=GRPO-Orchestrator-Test \
    trainer.experiment_name=orchestrator-gsm8k-smoke \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.save_freq=-1 \
    trainer.test_freq=1 \
    trainer.total_epochs=1

echo "=== Orchestrator test complete ==="
echo "=== Date: $(date) ==="
