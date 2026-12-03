import numpy as np
import os
import torch
from dotenv import load_dotenv

# Configuration
load_dotenv("config.env")

SHAPING = os.getenv("SHAPING", "True").strip().lower() == "true"


class RewardUtils:
    def __init__(self):
        pass

    @staticmethod
    def compute_team_reward(world_agents, rewards, device):
        # compute shaping rewards
        targets = [a for a in world_agents if not a.adversary]
        adversaries = [a for a in world_agents if a.adversary]

        if SHAPING:
            for adv in adversaries:
                min_distance = min(
                    np.linalg.norm(t.state.p_pos - adv.state.p_pos)
                    for t in targets
                )
                rewards[adv.name] -= 0.1 * min_distance

        team_rewards = torch.tensor(
            [rewards[adv.name] for adv in adversaries],
            dtype=torch.float32,
            device=device,
        )

        team_reward = team_rewards.mean()
        return team_reward.item()
