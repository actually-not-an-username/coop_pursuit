import os

import numpy as np
import torch
from dotenv import load_dotenv

from policies.Actor import Actor
from policies.CorrectionBlock import CorrectionBlock
from utils import EnvUtils, Utils
from utils.ObservationUtils import ObservationUtils

load_dotenv("config.env")

MAX_STEPS = int(os.getenv("MAX_STEPS", np.nan))


class EpisodeEvaluator:
    def __init__(self, actor: Actor, corrector: CorrectionBlock, device: torch.device):
        self.actor = actor
        self.corrector = corrector
        self.device = device

    @torch.no_grad()
    def evaluate_policy(
            self,
            seed: int,
            episodes: int,
            action_mode: str = "argmax",
            masking: bool = False,
            correction: bool = False,
    ) -> list[dict[str, float | bool | int | None]]:
        """Evaluate the actor on fixed episode seeds with optional sensor loss."""
        if action_mode not in {"argmax", "sample", "random"}:
            raise ValueError(f"Unknown evaluation action mode: {action_mode}")

        self.actor.eval()
        env = EnvUtils.get_env()
        episode_results = []
        try:
            predators = [agent for agent in env.possible_agents if "adversary" in agent]
            prey_agents = [agent for agent in env.possible_agents if "adversary" not in agent]
            for episode_index in range(episodes):
                episode_seed = seed + episode_index
                observations, _ = env.reset(seed=episode_seed)
                for agent_index, agent in enumerate(env.possible_agents):
                    env.action_space(agent).seed(episode_seed + agent_index + 1)

                hidden_state = Utils.init_hidden_state(len(predators), self.actor.hidden_dim)
                rnn_mask = Utils.init_rnn_mask(len(predators), 1)
                observation_utils = ObservationUtils(predators, self.device)
                episode_return = 0.0
                capture_step = None

                for step_index in range(MAX_STEPS):
                    if not env.agents:
                        break

                    predator_obs = torch.as_tensor(
                        np.stack([observations[agent] for agent in predators]),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    actor_obs = predator_obs
                    if masking:
                        observation_mask = observation_utils.get_observation_mask(step_index)
                        environment_obs = observation_utils.apply_sensor_failure(
                            step_index, predator_obs
                        )
                        if correction:
                            corrected_obs = self.corrector(
                                environment_obs.flatten().unsqueeze(0),
                                predator_obs.flatten().unsqueeze(0),
                            ).reshape_as(predator_obs)
                            actor_obs = torch.where(
                                observation_mask.bool(), predator_obs, corrected_obs
                            )
                        else:
                            actor_obs = environment_obs

                    actions = {
                        agent: env.action_space(agent).sample()
                        for agent in env.agents
                        if agent not in predators
                    }
                    if action_mode == "random":
                        actions.update({
                            agent: env.action_space(agent).sample() for agent in predators
                        })
                    else:
                        distribution, next_hidden_state = self.actor(actor_obs, hidden_state, rnn_mask)
                        predator_actions = (
                            distribution.probs.argmax(dim=-1)
                            if action_mode == "argmax"
                            else distribution.sample()
                        )
                        for index, agent in enumerate(predators):
                            actions[agent] = int(predator_actions[index].item())
                        hidden_state = next_hidden_state

                    observations, rewards, terminations, truncations, _ = env.step(actions)
                    episode_return += float(np.mean([rewards[agent] for agent in predators]))
                    if capture_step is None and all(
                            terminations.get(agent, False) for agent in prey_agents
                    ):
                        capture_step = step_index + 1
                    episode_done = all(
                        terminations.get(agent, False) or truncations.get(agent, False)
                        for agent in predators
                    )
                    rnn_mask = torch.full(
                        (len(predators), 1), 0.0 if episode_done else 1.0,
                        dtype=torch.float32,
                        device=self.device,
                    )
                    if episode_done:
                        break

                episode_results.append({
                    "return": episode_return,
                    "captured": capture_step is not None,
                    "capture_step": capture_step,
                })
        finally:
            env.close()

        return episode_results
