#!/bin/bash
#SBATCH --job-name=verl-orch-lean-test
#SBATCH --partition=h200
#SBATCH --qos=h200_lowest
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=/storage/home/vivc/code/verl/logs/verl-orch-lean-test-%j.log
#SBATCH --error=/storage/home/vivc/code/verl/logs/verl-orch-lean-test-%j.log

set -euxo pipefail

# ── Paths ──
VERL_DIR=/storage/home/vivc/code/verl
VENV_DIR=/storage/home/vivc/verl-venv
FORT_DIR=/storage/home/vivc/code/fort
MODEL_PATH=/checkpoint/scientific-reasoning/models/qwen3-8b
TRAIN_FILE=/checkpoint/scientific-reasoning/datasets/gsm8k/train.parquet
TEST_FILE=/checkpoint/scientific-reasoning/datasets/gsm8k/test.parquet

# Lean paths
LEAN_PROJECT_DIR="${FORT_DIR}/template"
REPL_BINARY="${FORT_DIR}/submodules/repl/.lake/build/bin/repl"

cd "${VERL_DIR}"
mkdir -p logs

echo "=== Node: $(hostname) ==="
echo "=== Date: $(date) ==="
nvidia-smi

# ── Activate venv ──
echo "=== Activating venv ==="
source "${VENV_DIR}/bin/activate"

# Add fort to PYTHONPATH so its modules can be imported
export PYTHONPATH="${FORT_DIR}/.venv/lib/python3.12/site-packages:${FORT_DIR}:${PYTHONPATH:-}"

# Ensure elan's lake is on PATH (not the conda wrapper)
export PATH="${HOME}/.elan/bin:${PATH}"

echo "Python: $(which python3) — $(python3 --version)"
echo "lake: $(which lake)"

# ── Unset proxy vars that may interfere on compute nodes ──
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY 2>/dev/null || true

# ── Verify imports ──
echo "=== Verifying imports ==="
python3 -c "
import verl
import torch
import vllm
print(f'verl OK')
print(f'torch {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')
from verl.experimental.agent_loop import OrchestratorAgentLoop
print(f'OrchestratorAgentLoop imported OK')
from verl.trainer.ppo.hierarchical_grpo import compute_hierarchical_grpo_advantage
print(f'hierarchical_grpo imported OK')

# Verify fort/Lean integration
from tools.execution.lean import LeanProofChecker, LeanRepl, LeanReplConfig
print(f'fort LeanRepl imported OK')

# Quick smoke test of the REPL
import subprocess, os
elan_lake = os.path.expanduser('~/.elan/bin/lake')
result = subprocess.run(
    [elan_lake, 'env', 'bash', '-c', 'echo \$LEAN_PATH'],
    cwd='${LEAN_PROJECT_DIR}',
    capture_output=True, text=True, timeout=30,
)
lean_path = result.stdout.strip()
print(f'Discovered LEAN_PATH: {lean_path}')

config = LeanReplConfig(
    cwd='${LEAN_PROJECT_DIR}',
    repl_command=['${REPL_BINARY}'],
    request_timeout=120.0,
    startup_timeout=300.0,
    env={'LEAN_PATH': lean_path},
)
repl = LeanRepl(config=config)
repl.start()
checker = LeanProofChecker(repl=repl, check_axioms=True)
result = checker.check_snippets(['theorem test : 1 + 1 = 2 := by norm_num'], timeout=120.0)
print(f'Lean proof check: valid={result.valid}, reason={result.reason}')
repl.close()
print('All imports and Lean integration OK')
"

# ── Launch hierarchical GRPO orchestrator test with Lean ──
echo "=== Launching orchestrator + Lean smoke test ==="
echo "Model: ${MODEL_PATH}"
echo "Lean project: ${LEAN_PROJECT_DIR}"
echo "REPL binary: ${REPL_BINARY}"

# Set VERL_LOGGING_LEVEL to INFO to see Lean checker logs
export VERL_LOGGING_LEVEL=INFO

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
    actor_rollout_ref.rollout.multi_turn.lean_project_dir="${LEAN_PROJECT_DIR}" \
    actor_rollout_ref.rollout.multi_turn.repl_binary="${REPL_BINARY}" \
    actor_rollout_ref.rollout.multi_turn.compile_timeout=60.0 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='[console,tensorboard]' \
    trainer.project_name=GRPO-Orchestrator-Lean-Test \
    trainer.experiment_name=orchestrator-lean-smoke \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.save_freq=-1 \
    trainer.test_freq=1 \
    trainer.total_epochs=1

echo "=== Orchestrator + Lean test complete ==="
echo "=== Date: $(date) ==="
