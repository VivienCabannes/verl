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

"""Process OrchestratorOutput into a batch for training.

Each OrchestratorOutput produces exactly ONE row in the training batch
(the orchestrator's own trajectory). Sub-agent trajectories and rewards
are stored in non_tensor_batch so the hierarchical GRPO advantage estimator
can use them without changing the batch size.
"""

import logging
from typing import Optional

import numpy as np
import torch
from tensordict import TensorDict

from verl.protocol import DataProto

from .orchestrator_agent_loop import OrchestratorOutput, SubTrajectory

logger = logging.getLogger(__name__)


def _pad_and_tensorize(
    ids: list[int],
    max_length: int,
    pad_value: int = 0,
    pad_side: str = "right",
) -> torch.Tensor:
    """Pad a list of token ids to max_length and return a 1D tensor."""
    if len(ids) >= max_length:
        return torch.tensor(ids[:max_length], dtype=torch.long)

    pad_size = max_length - len(ids)
    if pad_side == "left":
        return torch.tensor([pad_value] * pad_size + ids, dtype=torch.long)
    else:
        return torch.tensor(ids + [pad_value] * pad_size, dtype=torch.long)


def _make_attention_mask(ids_tensor: torch.Tensor, pad_value: int = 0) -> torch.Tensor:
    """Create attention mask: 1 for non-pad tokens, 0 for pad."""
    return (ids_tensor != pad_value).long()


def flatten_orchestrator_batch(
    outputs: list[OrchestratorOutput],
    prompt_length: int,
    response_length: int,
    pad_token_id: int = 0,
    theorem_ids: Optional[list[str]] = None,
    rollout_indices: Optional[list[int]] = None,
) -> DataProto:
    """Convert OrchestratorOutputs into a DataProto batch.

    Produces exactly one row per output (the orchestrator trajectory).
    Sub-agent trajectories are stored in non_tensor_batch["sub_trajectories"]
    and non_tensor_batch["subtask_rewards"] for the hierarchical GRPO
    advantage estimator.

    Args:
        outputs: List of OrchestratorOutput from the orchestrator agent loop.
        prompt_length: Max prompt length for padding.
        response_length: Max response length for padding.
        pad_token_id: Token ID used for padding.
        theorem_ids: Optional list of theorem identifiers (one per output).
        rollout_indices: Optional list of rollout indices (one per output).

    Returns:
        DataProto with one row per output.
    """
    if theorem_ids is None:
        theorem_ids = [str(i) for i in range(len(outputs))]
    if rollout_indices is None:
        rollout_indices = list(range(len(outputs)))

    all_input_ids = []
    all_attention_mask = []
    all_response_mask = []
    all_position_ids = []
    all_logprobs = []

    # Non-tensor batch fields
    all_uids = []
    all_roles = []
    all_rewards = []
    all_sub_trajectories = []  # list of list[SubTrajectory]
    all_subtask_rewards = []  # list of dict[str, list[float]]

    for out_idx, output in enumerate(outputs):
        thm_id = theorem_ids[out_idx]

        # --- Orchestrator row ---
        orch_prompt = _pad_and_tensorize(
            output.prompt_ids, prompt_length, pad_token_id, pad_side="left"
        )
        orch_response = _pad_and_tensorize(
            output.response_ids, response_length, pad_token_id, pad_side="right"
        )
        orch_input_ids = torch.cat([orch_prompt, orch_response])

        orch_prompt_mask = _make_attention_mask(orch_prompt, pad_token_id)
        orch_response_attn = _make_attention_mask(orch_response, pad_token_id)
        orch_attention_mask = torch.cat([orch_prompt_mask, orch_response_attn])

        orch_resp_mask = _pad_and_tensorize(
            output.response_mask, response_length, 0, pad_side="right"
        )
        # Multiply by response attention mask to zero out padding
        orch_resp_mask = orch_resp_mask * orch_response_attn

        cumsum = orch_attention_mask.cumsum(dim=0)
        orch_pos_ids = (cumsum - 1).clamp(min=0) * orch_attention_mask

        # Logprobs
        if output.response_logprobs:
            orch_lp = _pad_and_tensorize(
                output.response_logprobs, response_length, 0.0, pad_side="right"
            ).float()
        else:
            orch_lp = torch.zeros(response_length, dtype=torch.float32)

        all_input_ids.append(orch_input_ids)
        all_attention_mask.append(orch_attention_mask)
        all_response_mask.append(orch_resp_mask)
        all_position_ids.append(orch_pos_ids)
        all_logprobs.append(orch_lp)

        orch_uid = f"thm_{thm_id}"
        all_uids.append(orch_uid)
        all_roles.append("orchestrator")
        all_rewards.append(output.reward_score if output.reward_score is not None else 0.0)

        # Store sub-agent data as metadata (not as separate batch rows)
        all_sub_trajectories.append(output.sub_trajectories)
        all_subtask_rewards.append(output.subtask_rewards)

    if not all_input_ids:
        raise ValueError("No rows produced from orchestrator outputs.")

    # Stack into batch tensors
    batch_input_ids = torch.stack(all_input_ids)
    batch_attention_mask = torch.stack(all_attention_mask)
    batch_response_mask = torch.stack(all_response_mask)
    batch_position_ids = torch.stack(all_position_ids)
    batch_logprobs = torch.stack(all_logprobs)

    # Split input_ids into prompts and responses for compatibility
    batch_prompts = batch_input_ids[:, :prompt_length]
    batch_responses = batch_input_ids[:, prompt_length:]

    # Create reward tensor (placed at last response position for GRPO)
    batch_rewards = torch.zeros(len(all_rewards), response_length, dtype=torch.float32)
    for i, reward in enumerate(all_rewards):
        resp_mask = batch_response_mask[i]
        nonzero = resp_mask.nonzero()
        if len(nonzero) > 0:
            last_pos = nonzero[-1].item()
            batch_rewards[i, last_pos] = reward
        else:
            batch_rewards[i, 0] = reward

    tensor_batch = TensorDict(
        {
            "input_ids": batch_input_ids,
            "attention_mask": batch_attention_mask,
            "response_mask": batch_response_mask,
            "position_ids": batch_position_ids,
            "prompts": batch_prompts,
            "responses": batch_responses,
            "rm_scores": batch_rewards,
        },
        batch_size=len(all_input_ids),
    )

    non_tensor_batch = {
        "uid": np.array(all_uids),
        "role": np.array(all_roles),
        "sub_trajectories": np.array(all_sub_trajectories, dtype=object),
        "subtask_rewards": np.array(all_subtask_rewards, dtype=object),
    }

    return DataProto(batch=tensor_batch, non_tensor_batch=non_tensor_batch)
