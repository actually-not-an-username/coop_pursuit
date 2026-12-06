import numpy as np
import os
import torch
from dotenv import load_dotenv

# Configuration
load_dotenv("config.env")

SHAPING = os.getenv("SHAPING", "True").strip().lower() == "true"
REWARD_SMOOTH_ENABLED = (
        os.getenv("REWARD_SMOOTH_ENABLED", "True").strip().lower() == "true"
)
REWARD_SMOOTH_SIGMA = float(os.getenv("REWARD_SMOOTH_SIGMA", "0.9"))
REWARD_SMOOTH_HORIZON = int(os.getenv("REWARD_SMOOTH_HORIZON", "3"))


class RewardUtils:
    def __init__(self):
        pass

    @staticmethod
    def gaussian_smooth(
            rewards: torch.Tensor,
            sigma: float = REWARD_SMOOTH_SIGMA,
            horizon: int = REWARD_SMOOTH_HORIZON,
    ) -> torch.Tensor:
        # Implementation of section 4.2.1

        # input validation
        if rewards.dim() != 1:
            raise ValueError(
                f"rewards must be shaped [T], got {tuple(rewards.shape)}."
            )
        if not rewards.is_floating_point():
            raise TypeError("rewards must be a floating point tensor.")

        num_steps = rewards.shape[0]

        # there's nothing to do in this scenario so leave early
        if num_steps == 0 or horizon <= 0 or sigma <= 0:
            return rewards.clone()

        # Generate a list like of the time steps i.e. [-3, -2, -1, 0, 1, 2, 3] for horizon = 3
        offsets = torch.arange(
            -horizon,
            horizon + 1,
            device=rewards.device,
            dtype=torch.long,
        )

        # Equation 12 of RMIO paper this is called f_i -> build a normalized Gaussian kernel
        kernel = torch.exp(
            -(offsets ** 2) / (2.0 * sigma ** 2)
        )
        kernel = kernel / kernel.sum()

        # Apply the kernel, clipping indices at episode boundaries
        steps = torch.arange(num_steps, device=rewards.device)
        max_steps = num_steps - 1
        smoothed = torch.zeros_like(rewards)
        weight_sum = torch.zeros_like(rewards)

        # Equation 11 - Make the sum
        # Accumulate each kernel application against the reward, however,
        # clipping out-of-episode indices to the nearest valid step (clamp).
        for offset, weight in zip(offsets, kernel):
            target_idx = (steps + offset).clamp(0, max_steps)

            smoothed.index_add_(0, target_idx, rewards * weight)
            weight_sum.index_add_(
                0, target_idx, torch.full_like(rewards, weight)
            )

        # Normalize each step to account for boundary clipping since a step can be aggregated more than once
        smoothed = smoothed / weight_sum.clamp_min(torch.finfo(rewards.dtype).tiny)

        # Preserve the total reward across the episode
        raw_total = rewards.sum()
        smooth_total = smoothed.sum()

        # Preserve the total reward after smoothing.
        total_delta = raw_total - smooth_total

        smoothed = smoothed + total_delta / num_steps
        return smoothed

    @staticmethod
    def compute_team_reward(world_agents, rewards, device):
        # compute shaping rewards
        targets = [a for a in world_agents if not a.adversary]
        adversaries = [a for a in world_agents if a.adversary]

        # Same shaping as the MAPPO blackout experiment: every pursuer is charged
        # 0.1 x the SUM of all pursuers' distances to the nearest prey (a shared team
        # penalty), so the team reward is env reward - 0.1 * sum(d), not - 0.1 * mean(d).
        shaping = 0.0
        if SHAPING:
            for adv in adversaries:
                shaping -= 0.1 * float(min(
                    np.linalg.norm(t.state.p_pos - adv.state.p_pos)
                    for t in targets
                ))

        team_rewards = torch.tensor(
            [rewards[adv.name] + shaping for adv in adversaries],
            dtype=torch.float32,
            device=device,
        )

        team_reward = team_rewards.mean()
        return team_reward.item()
