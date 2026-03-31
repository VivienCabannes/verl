#!/bin/bash
#SBATCH --job-name=verl-lean-orchestrator
#SBATCH --partition=h200
#SBATCH --qos=h200_lowest
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --output=/storage/home/vivc/code/verl/logs/verl-lean-orch-%j.log
#SBATCH --error=/storage/home/vivc/code/verl/logs/verl-lean-orch-%j.log

set -euxo pipefail

# ── Paths ──
VERL_DIR=/storage/home/vivc/code/verl
VENV_DIR=/storage/home/vivc/verl-venv
MODEL_PATH=/checkpoint/scientific-reasoning/models/qwen3-8b
LEAN_PROJECT_DIR=/storage/home/vivc/code/fort/template
TRAIN_FILE=/checkpoint/scientific-reasoning/datasets/miniF2F/miniF2F_verl_train.parquet
TEST_FILE=/checkpoint/scientific-reasoning/datasets/miniF2F/miniF2F_verl_test.parquet

cd "${VERL_DIR}"
mkdir -p logs

echo "=== Node: $(hostname) ==="
echo "=== Date: $(date) ==="
nvidia-smi

# ── Activate venv ──
source "${VENV_DIR}/bin/activate"
echo "Python: $(which python3) — $(python3 --version)"

# Ensure elan/lake is in PATH
export PATH="${HOME}/.elan/bin:${PATH}"

# Unset proxy vars that may interfere on compute nodes
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY 2>/dev/null || true

# ── Verify imports ──
echo "=== Verifying imports ==="
python3 -c "
import verl
import torch
import vllm
print(f'verl OK, torch {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')
print(f'vllm {vllm.__version__}')
import fort_lean_shim
from fort.tools.execution.lean import LeanProofChecker, LeanRepl, LeanReplConfig
print('fort Lean imports OK')
from verl.experimental.agent_loop import OrchestratorAgentLoop
print('OrchestratorAgentLoop imported OK')
from verl.trainer.ppo.hierarchical_grpo import compute_hierarchical_grpo_advantage
print('hierarchical_grpo imported OK')
"

# ── Verify Lean REPL ──
echo "=== Verifying Lean REPL ==="
python3 -c "
import fort_lean_shim
from fort.tools.execution.lean import LeanProofChecker, LeanRepl, LeanReplConfig
config = LeanReplConfig(cwd='${LEAN_PROJECT_DIR}', startup_timeout=300)
repl = LeanRepl(config=config)
repl.start()
checker = LeanProofChecker(repl=repl)
result = checker.check_snippets(['import Mathlib\ntheorem test : 1 + 1 = 2 := by norm_num'], timeout=60)
print(f'Lean REPL OK: valid={result.valid}')
repl.close()
"

# ── Verify dataset ──
echo "=== Checking dataset ==="
python3 -c "
import pyarrow.parquet as pq
for split, path in [('train', '${TRAIN_FILE}'), ('test', '${TEST_FILE}')]:
    t = pq.read_table(path)
    print(f'{split}: {len(t)} rows, columns: {t.column_names}')
"

# ── Launch hierarchical GRPO Lean orchestrator training ──
echo "=== Launching Lean orchestrator training ==="
echo "Model: ${MODEL_PATH}"
echo "Train: ${TRAIN_FILE} (63 easy MiniF2F problems)"
echo "Test: ${TEST_FILE} (244 MiniF2F valid problems)"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=hierarchical_grpo \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE}" \
    data.train_batch_size=16 \
    data.max_prompt_length=1024 \
    data.max_response_length=2048 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=${MODEL_PATH} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.rollout.agent.default_agent_loop=orchestrator_agent \
    actor_rollout_ref.rollout.multi_turn.enable=true \
    actor_rollout_ref.rollout.multi_turn.num_agents_per_task=2 \
    actor_rollout_ref.rollout.multi_turn.max_subtasks=2 \
    actor_rollout_ref.rollout.multi_turn.max_subagent_response_length=512 \
    actor_rollout_ref.rollout.multi_turn.lean_project_dir=${LEAN_PROJECT_DIR} \
    actor_rollout_ref.rollout.multi_turn.compile_timeout=60 \
    actor_rollout_ref.rollout.multi_turn.check_axioms=true \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='[console,tensorboard]' \
    trainer.project_name=GRPO-Lean-Orchestrator \
    trainer.experiment_name=lean-minif2f-debug \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.total_epochs=4

echo "=== Training complete ==="
echo "=== Date: $(date) ==="
