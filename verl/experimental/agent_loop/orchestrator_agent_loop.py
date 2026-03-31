# Copyright 2025 The verl Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Orchestrator agent loop for hierarchical multi-agent Lean theorem proving.

The orchestrator decomposes a theorem into sub-tasks, dispatches sub-agents to
attempt each sub-task (with GRPO grouping), collects results, and assembles a
final proof. All trajectories (orchestrator + sub-agents) are flattened into
a single batch for training.
"""

import asyncio
import json
import logging
import os
import time
from enum import Enum
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from verl.experimental.agent_loop.agent_loop import (
    AgentLoopBase,
    AgentLoopMetrics,
    AgentLoopOutput,
    register,
)
from verl.utils.profiler import simple_timer
from verl.workers.rollout.replica import TokenOutput

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


# ---------------------------------------------------------------------------
# Prompts (loaded from files or inline defaults)
# ---------------------------------------------------------------------------

_PROMPTS_DIR = Path(__file__).parent / "prompts"


def _load_prompt(filename: str) -> str:
    path = _PROMPTS_DIR / filename
    if path.exists():
        return path.read_text()
    return ""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


class SubTaskSpec(BaseModel):
    """A single sub-task produced by the orchestrator's decomposition."""

    id: str
    description: str
    lean_header: str = ""
    success_type: str = "lean_check"  # or "orchestrator_judge"
    success_criteria: str = ""


class DecompositionPlan(BaseModel):
    """The orchestrator's full decomposition of a theorem."""

    subtasks: list[SubTaskSpec] = []
    assembly_plan: str = ""


class SubTrajectory(BaseModel):
    """A single sub-agent trajectory."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    prompt_ids: list[int]
    response_ids: list[int]
    response_mask: list[int]
    response_logprobs: Optional[list[float]] = None
    reward: float = 0.0
    subtask_id: str = ""
    extra_fields: dict[str, Any] = {}


class OrchestratorOutput(AgentLoopOutput):
    """Extended output that carries sub-agent trajectories alongside the orchestrator's own."""

    sub_trajectories: list[SubTrajectory] = []
    subtask_rewards: dict[str, list[float]] = {}
    final_proof_valid: bool = False


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class OrchestratorState(Enum):
    PENDING = "pending"
    GENERATING_PLAN = "generating_plan"
    DISPATCHING_SUBTASKS = "dispatching_subtasks"
    COLLECTING_RESULTS = "collecting_results"
    ASSEMBLING_PROOF = "assembling_proof"
    VERIFYING = "verifying"
    TERMINATED = "terminated"


# ---------------------------------------------------------------------------
# Main agent loop
# ---------------------------------------------------------------------------


@register("orchestrator_agent")
class OrchestratorAgentLoop(AgentLoopBase):
    """Hierarchical orchestrator that decomposes theorems, dispatches sub-agents,
    and assembles final proofs for Lean theorem proving with GRPO training."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        mt = self.rollout_config.multi_turn
        self.num_agents_per_task: int = getattr(mt, "num_agents_per_task", 5)
        self.max_subtasks: int = getattr(mt, "max_subtasks", 8)
        self.max_subagent_response_length: int = getattr(mt, "max_subagent_response_length", 512)

        self.prompt_length = self.rollout_config.prompt_length
        self.response_length = self.rollout_config.response_length

        # Lean tool config
        self.lean_project_dir: str = getattr(mt, "lean_project_dir", None) or "."
        self.repl_binary: Optional[str] = getattr(mt, "repl_binary", None)
        self.compile_timeout: float = getattr(mt, "compile_timeout", 120.0)
        self.check_axioms: bool = getattr(mt, "check_axioms", True)

        # Prompts
        self.orchestrator_system_prompt = _load_prompt("orchestrator_system.txt")
        self.subagent_system_prompt = _load_prompt("subagent_system.txt")
        self.judge_system_prompt = _load_prompt("judge_system.txt")
        self.assembler_system_prompt = _load_prompt("assembler_system.txt")

        # Lazy lean checker
        self._lean_checker = None

    def _get_lean_checker(self):
        """Lazily initialize the LeanProofChecker.

        Uses 'lake env <repl_binary>' as the repl command so that LEAN_PATH
        is automatically set from the lake project context. Falls back to
        auto-discovering LEAN_PATH via 'lake env' if needed.
        """
        if self._lean_checker is None:
            try:
                # Try shim first (registers fort.* modules without fastmcp)
                try:
                    import fort_lean_shim  # noqa: F401
                except ImportError:
                    pass
                # First try standard import (works if fort is pip-installed)
                from fort.tools.execution.lean import LeanProofChecker, LeanRepl, LeanReplConfig
            except ImportError:
                try:
                    # Fallback: import from fort repo path (set PYTHONPATH in launch script)
                    from tools.execution.lean import LeanProofChecker, LeanRepl, LeanReplConfig
                except ImportError:
                    logger.warning("fort/Lean packages not available. Lean checking disabled.")
                    return None

            try:
                # Discover LEAN_PATH from the lake project
                lean_env = self._discover_lean_env()

                if self.repl_binary:
                    # Use direct binary path — LEAN_PATH is set via env dict
                    repl_command = [self.repl_binary]
                else:
                    repl_command = ["lake", "exe", "repl"]

                repl_config = LeanReplConfig(
                    cwd=self.lean_project_dir,
                    repl_command=repl_command,
                    request_timeout=self.compile_timeout,
                    startup_timeout=300.0,
                    env=lean_env,
                )
                repl = LeanRepl(config=repl_config)
                repl.start()
                self._lean_checker = LeanProofChecker(repl=repl, check_axioms=self.check_axioms)
                logger.info("Lean checker initialized successfully.")
            except Exception as e:
                logger.warning(f"Failed to start Lean checker: {e}. Lean checking disabled.")
        return self._lean_checker

    def _discover_lean_env(self) -> dict[str, str]:
        """Discover LEAN_PATH from the lake project directory."""
        import shutil
        import subprocess

        # Find the correct lake binary (prefer elan-managed one)
        lake_bin = shutil.which("lake")
        elan_lake = os.path.expanduser("~/.elan/bin/lake")
        if os.path.exists(elan_lake):
            lake_bin = elan_lake

        if not lake_bin:
            logger.warning("lake binary not found; LEAN_PATH may not be set correctly.")
            return {}

        try:
            result = subprocess.run(
                [lake_bin, "env", "bash", "-c", "echo $LEAN_PATH"],
                cwd=self.lean_project_dir,
                capture_output=True,
                text=True,
                timeout=30,
            )
            lean_path = result.stdout.strip()
            if lean_path:
                logger.info(f"Discovered LEAN_PATH: {lean_path}")
                return {"LEAN_PATH": lean_path}
        except Exception as e:
            logger.warning(f"Failed to discover LEAN_PATH via lake env: {e}")

        return {}

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> OrchestratorOutput:
        """Run the orchestrator agent loop.

        Args:
            sampling_params: LLM sampling parameters.
            **kwargs: Must include 'raw_prompt' (list of message dicts).

        Returns:
            OrchestratorOutput with orchestrator trajectory + sub-agent trajectories.
        """
        messages = list(kwargs["raw_prompt"])
        request_id = uuid4().hex
        metrics: dict[str, Any] = {}

        # State
        all_prompt_ids: list[int] = []
        all_response_ids: list[int] = []
        all_response_mask: list[int] = []
        all_response_logprobs: list[float] = []
        sub_trajectories: list[SubTrajectory] = []
        subtask_rewards: dict[str, list[float]] = {}
        plan: Optional[DecompositionPlan] = None
        best_sub_results: dict[str, str] = {}  # subtask_id -> best response text
        final_proof_valid = False

        state = OrchestratorState.PENDING

        while state != OrchestratorState.TERMINATED:
            if state == OrchestratorState.PENDING:
                state = OrchestratorState.GENERATING_PLAN

            elif state == OrchestratorState.GENERATING_PLAN:
                plan, gen_data = await self._generate_plan(
                    messages, sampling_params, request_id, metrics
                )
                all_prompt_ids = gen_data["prompt_ids"]
                all_response_ids.extend(gen_data["response_ids"])
                all_response_mask.extend(gen_data["response_mask"])
                if gen_data.get("logprobs"):
                    all_response_logprobs.extend(gen_data["logprobs"])

                if not plan or not plan.subtasks:
                    state = OrchestratorState.TERMINATED
                else:
                    state = OrchestratorState.DISPATCHING_SUBTASKS

            elif state == OrchestratorState.DISPATCHING_SUBTASKS:
                sub_results = await self._dispatch_subtasks(
                    plan, sampling_params, request_id, metrics
                )
                sub_trajectories = sub_results["trajectories"]
                subtask_rewards = sub_results["rewards"]
                best_sub_results = sub_results["best_results"]
                state = OrchestratorState.ASSEMBLING_PROOF

            elif state == OrchestratorState.ASSEMBLING_PROOF:
                assembly_data = await self._assemble_proof(
                    messages, plan, best_sub_results, sampling_params, request_id, metrics
                )
                all_response_ids.extend(assembly_data["response_ids"])
                all_response_mask.extend(assembly_data["response_mask"])
                if assembly_data.get("logprobs"):
                    all_response_logprobs.extend(assembly_data["logprobs"])
                state = OrchestratorState.VERIFYING

            elif state == OrchestratorState.VERIFYING:
                final_proof_text = assembly_data.get("proof_text", "")
                final_proof_valid = await self._verify_proof(final_proof_text, metrics)
                state = OrchestratorState.TERMINATED

        # Truncate to response_length
        response_ids = all_response_ids[: self.response_length]
        response_mask = all_response_mask[: self.response_length]
        response_logprobs = (
            all_response_logprobs[: self.response_length] if all_response_logprobs else None
        )

        return OrchestratorOutput(
            prompt_ids=all_prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=response_logprobs,
            reward_score=1.0 if final_proof_valid else 0.0,
            num_turns=1,
            metrics=AgentLoopMetrics(
                generate_sequences=metrics.get("generate_plan", 0.0) + metrics.get("assemble_proof", 0.0),
                tool_calls=metrics.get("dispatch_subtasks", 0.0),
            ),
            extra_fields={},
            sub_trajectories=sub_trajectories,
            subtask_rewards=subtask_rewards,
            final_proof_valid=final_proof_valid,
        )

    # ------------------------------------------------------------------
    # Phase 1: Generate decomposition plan
    # ------------------------------------------------------------------

    async def _generate_plan(
        self,
        messages: list[dict],
        sampling_params: dict[str, Any],
        request_id: str,
        metrics: dict,
    ) -> tuple[Optional[DecompositionPlan], dict]:
        """Ask the LLM to decompose the theorem into sub-tasks."""
        plan_messages = list(messages)
        if self.orchestrator_system_prompt:
            plan_messages.insert(0, {"role": "system", "content": self.orchestrator_system_prompt})

        prompt_ids = await self.apply_chat_template(plan_messages)

        with simple_timer("generate_plan", metrics):
            output: TokenOutput = await self.server_manager.generate(
                request_id=f"{request_id}_plan",
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
            )

        response_ids = output.token_ids
        response_mask = [1] * len(response_ids)
        logprobs = output.log_probs if output.log_probs else []

        # Parse the plan from LLM response
        response_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)
        plan = self._parse_plan(response_text)

        # Limit subtasks
        if plan and len(plan.subtasks) > self.max_subtasks:
            plan.subtasks = plan.subtasks[: self.max_subtasks]

        return plan, {
            "prompt_ids": prompt_ids,
            "response_ids": response_ids,
            "response_mask": response_mask,
            "logprobs": logprobs,
        }

    def _parse_plan(self, response_text: str) -> Optional[DecompositionPlan]:
        """Parse the orchestrator's JSON decomposition plan from LLM output."""
        # Try to find JSON in the response
        try:
            # Look for JSON block in markdown
            import re

            json_match = re.search(r"```(?:json)?\s*\n(.*?)```", response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                # Try parsing the whole response as JSON
                json_str = response_text

            data = json.loads(json_str)
            return DecompositionPlan(**data)
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"Failed to parse decomposition plan: {e}")
            # Fallback: create a single subtask with the whole theorem
            return DecompositionPlan(
                subtasks=[
                    SubTaskSpec(
                        id="full_proof",
                        description="Prove the full theorem directly.",
                        success_type="lean_check",
                    )
                ],
                assembly_plan="Use the sub-agent's proof directly.",
            )

    # ------------------------------------------------------------------
    # Phase 2: Dispatch sub-agents
    # ------------------------------------------------------------------

    async def _dispatch_subtasks(
        self,
        plan: DecompositionPlan,
        sampling_params: dict[str, Any],
        request_id: str,
        metrics: dict,
    ) -> dict:
        """Dispatch K sub-agents per sub-task, collect trajectories and rewards."""
        all_trajectories: list[SubTrajectory] = []
        all_rewards: dict[str, list[float]] = {}
        best_results: dict[str, str] = {}

        # Launch all sub-agents concurrently
        tasks = []
        task_metadata = []
        for subtask in plan.subtasks:
            for agent_idx in range(self.num_agents_per_task):
                tasks.append(
                    self._run_subagent(subtask, sampling_params, request_id, agent_idx)
                )
                task_metadata.append(subtask)

        with simple_timer("dispatch_subtasks", metrics):
            results = await asyncio.gather(*tasks, return_exceptions=True)

        # Collect results grouped by subtask
        idx = 0
        for subtask in plan.subtasks:
            subtask_trajectories: list[SubTrajectory] = []
            subtask_scores: list[float] = []

            for _agent_idx in range(self.num_agents_per_task):
                result = results[idx]
                idx += 1

                if isinstance(result, Exception):
                    logger.warning(f"Sub-agent failed for subtask {subtask.id}: {result}")
                    continue

                trajectory, score, response_text = result
                trajectory.subtask_id = subtask.id
                trajectory.reward = score
                subtask_trajectories.append(trajectory)
                subtask_scores.append(score)

            # Select best result for this subtask
            if subtask_trajectories:
                best_idx = max(range(len(subtask_scores)), key=lambda i: subtask_scores[i])
                best_text = self.tokenizer.decode(
                    subtask_trajectories[best_idx].response_ids, skip_special_tokens=True
                )
                best_results[subtask.id] = best_text

            all_trajectories.extend(subtask_trajectories)
            all_rewards[subtask.id] = subtask_scores

        return {
            "trajectories": all_trajectories,
            "rewards": all_rewards,
            "best_results": best_results,
        }

    async def _run_subagent(
        self,
        subtask: SubTaskSpec,
        sampling_params: dict[str, Any],
        request_id: str,
        agent_idx: int,
    ) -> tuple[SubTrajectory, float, str]:
        """Run a single sub-agent attempt on a subtask."""
        # Build sub-agent messages
        sub_messages = []
        if self.subagent_system_prompt:
            sub_messages.append({"role": "system", "content": self.subagent_system_prompt})

        user_content = f"## Sub-task: {subtask.id}\n\n{subtask.description}"
        if subtask.lean_header:
            user_content += f"\n\n### Lean header:\n```lean\n{subtask.lean_header}\n```"
        if subtask.success_criteria:
            user_content += f"\n\n### Success criteria:\n{subtask.success_criteria}"

        sub_messages.append({"role": "user", "content": user_content})

        prompt_ids = await self.apply_chat_template(sub_messages)

        # Use a modified sampling params with limited response length
        sub_sampling_params = dict(sampling_params)
        sub_sampling_params["max_tokens"] = min(
            sub_sampling_params.get("max_tokens", self.max_subagent_response_length),
            self.max_subagent_response_length,
        )

        output: TokenOutput = await self.server_manager.generate(
            request_id=f"{request_id}_sub_{subtask.id}_{agent_idx}",
            prompt_ids=prompt_ids,
            sampling_params=sub_sampling_params,
        )

        response_ids = output.token_ids
        response_mask = [1] * len(response_ids)
        logprobs = output.log_probs if output.log_probs else None

        response_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)

        # Grade the sub-agent response
        score = await self._grade_subagent(subtask, response_text)

        trajectory = SubTrajectory(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=logprobs,
            reward=score,
            subtask_id=subtask.id,
        )

        return trajectory, score, response_text

    async def _grade_subagent(self, subtask: SubTaskSpec, response_text: str) -> float:
        """Grade a sub-agent's response.

        Uses Lean compilation if success_type is 'lean_check', otherwise
        falls back to a simple heuristic (or LLM judge in future).
        """
        if subtask.success_type == "lean_check":
            return await self._lean_check_subtask(subtask, response_text)
        else:
            # orchestrator_judge: for now return 0.5 as neutral score
            # A full implementation would call the LLM with judge_system_prompt
            return 0.5

    async def _lean_check_subtask(self, subtask: SubTaskSpec, response_text: str) -> float:
        """Check a sub-agent's Lean proof using the compiler."""
        checker = self._get_lean_checker()
        if checker is None:
            return 0.0

        # Extract code from the response
        import re

        code_match = re.search(r"```lean\s*\n(.*?)```", response_text, re.DOTALL)
        if code_match:
            code = code_match.group(1).strip()
        else:
            code = response_text.strip()

        if not code:
            return 0.0

        # If there's a lean_header, prepend it
        if subtask.lean_header:
            # The header already contains the theorem statement opening
            full_code = f"{subtask.lean_header}\n{code}"
        else:
            full_code = code

        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: checker.check_snippets([full_code], timeout=self.compile_timeout),
            )
            return 1.0 if result.valid else 0.0
        except Exception as e:
            logger.warning(f"Lean check failed for subtask {subtask.id}: {e}")
            return 0.0

    # ------------------------------------------------------------------
    # Phase 3: Assemble final proof
    # ------------------------------------------------------------------

    async def _assemble_proof(
        self,
        original_messages: list[dict],
        plan: DecompositionPlan,
        best_sub_results: dict[str, str],
        sampling_params: dict[str, Any],
        request_id: str,
        metrics: dict,
    ) -> dict:
        """Ask the LLM to assemble the final proof from best sub-results."""
        assembly_messages = []
        if self.assembler_system_prompt:
            assembly_messages.append({"role": "system", "content": self.assembler_system_prompt})

        # Build context with theorem + sub-results
        parts = ["## Original theorem\n"]
        if original_messages:
            for msg in original_messages:
                if msg["role"] == "user":
                    parts.append(msg["content"])

        parts.append("\n## Sub-task results\n")
        for subtask in plan.subtasks:
            result_text = best_sub_results.get(subtask.id, "(no valid result)")
            parts.append(f"### {subtask.id}: {subtask.description}\n{result_text}\n")

        if plan.assembly_plan:
            parts.append(f"\n## Assembly plan\n{plan.assembly_plan}\n")

        parts.append(
            "\n## Task\nAssemble a complete, valid Lean 4 proof from the sub-task results above. "
            "Output ONLY the final Lean code in a ```lean code block."
        )

        assembly_messages.append({"role": "user", "content": "\n".join(parts)})

        prompt_ids = await self.apply_chat_template(assembly_messages)

        with simple_timer("assemble_proof", metrics):
            output: TokenOutput = await self.server_manager.generate(
                request_id=f"{request_id}_assemble",
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
            )

        response_ids = output.token_ids
        response_mask = [1] * len(response_ids)
        logprobs = output.log_probs if output.log_probs else []

        proof_text = self.tokenizer.decode(response_ids, skip_special_tokens=True)

        return {
            "response_ids": response_ids,
            "response_mask": response_mask,
            "logprobs": logprobs,
            "proof_text": proof_text,
        }

    # ------------------------------------------------------------------
    # Phase 4: Verify final proof
    # ------------------------------------------------------------------

    async def _verify_proof(self, proof_text: str, metrics: dict) -> bool:
        """Verify the assembled proof by running it through the Lean compiler."""
        import re

        code_match = re.search(r"```lean\s*\n(.*?)```", proof_text, re.DOTALL)
        if code_match:
            code = code_match.group(1).strip()
        else:
            code = proof_text.strip()

        if not code:
            return False

        checker = self._get_lean_checker()
        if checker is None:
            return False

        try:
            loop = asyncio.get_event_loop()
            with simple_timer("verify_proof", metrics):
                result = await loop.run_in_executor(
                    None,
                    lambda: checker.check_snippets([code], timeout=self.compile_timeout),
                )
            return result.valid
        except Exception as e:
            logger.warning(f"Final proof verification failed: {e}")
            return False
