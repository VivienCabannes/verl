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

"""Hierarchical GRPO advantage estimator for multi-agent orchestrator training.

Two-level GRPO grouping:
- Orchestrator level: rollouts of the same theorem grouped by theorem_id.
- Sub-agent level: rollouts of the same sub-task grouped by subtask_id.

Each level computes advantages independently using the standard GRPO formula,
then the results are concatenated back into a single batch.
"""

from typing import Optional

import numpy as np
import torch

from verl.trainer.config import AlgoConfig
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage, register_adv_est


@register_adv_est("hierarchical_grpo")
def compute_hierarchical_grpo_advantage(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
    config: Optional[AlgoConfig] = None,
    role_mask: Optional[np.ndarray] = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute hierarchical GRPO advantage with two-level grouping.

    Splits the batch by role (orchestrator vs subagent), computes GRPO advantages
    independently for each role using their respective group indices, then
    recombines into the original batch order.

    Args:
        token_level_rewards: shape (bs, response_length)
        response_mask: shape (bs, response_length)
        index: group IDs per row (theorem_id for orchestrators, subtask_id for sub-agents)
        epsilon: small value to avoid division by zero
        norm_adv_by_std_in_grpo: whether to normalize by std (True=GRPO, False=Dr.GRPO)
        config: algorithm configuration
        role_mask: array of "orchestrator" or "subagent" per row. If None, falls
            back to standard GRPO (all rows treated as one group level).

    Returns:
        advantages: shape (bs, response_length)
        returns: shape (bs, response_length)
    """
    if role_mask is None:
        # Fallback to standard GRPO when no role information is available
        return compute_grpo_outcome_advantage(
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=index,
            epsilon=epsilon,
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            config=config,
        )

    bs = token_level_rewards.shape[0]
    advantages = torch.zeros_like(token_level_rewards)
    returns = torch.zeros_like(token_level_rewards)

    # Split indices by role
    orch_indices = [i for i in range(bs) if role_mask[i] == "orchestrator"]
    subagent_indices = [i for i in range(bs) if role_mask[i] == "subagent"]

    # Compute GRPO advantages for orchestrator rows
    if len(orch_indices) > 0:
        orch_idx = np.array(orch_indices)
        orch_adv, orch_ret = compute_grpo_outcome_advantage(
            token_level_rewards=token_level_rewards[orch_idx],
            response_mask=response_mask[orch_idx],
            index=index[orch_idx],
            epsilon=epsilon,
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            config=config,
        )
        advantages[orch_idx] = orch_adv
        returns[orch_idx] = orch_ret

    # Compute GRPO advantages for sub-agent rows
    if len(subagent_indices) > 0:
        sub_idx = np.array(subagent_indices)
        sub_adv, sub_ret = compute_grpo_outcome_advantage(
            token_level_rewards=token_level_rewards[sub_idx],
            response_mask=response_mask[sub_idx],
            index=index[sub_idx],
            epsilon=epsilon,
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            config=config,
        )
        advantages[sub_idx] = sub_adv
        returns[sub_idx] = sub_ret

    return advantages, returns
