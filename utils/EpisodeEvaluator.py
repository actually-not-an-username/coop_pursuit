import os

import numpy as np
import torch
from dotenv import load_dotenv

from policies.Actor import Actor
from policies.CorrectionBlock import CorrectionBlock
from policies.WorldModel import WorldModel
from utils import EnvUtils, Utils
from utils.ObservationUtils import ObservationUtils

load_dotenv("config.env")

MAX_STEPS = int(os.getenv("MAX_STEPS", np.nan))


class EpisodeEvaluator:
    def __init__(self,
                 actor: Actor,
                 corrector: CorrectionBlock,
                 world_model: WorldModel,
                 device: torch.device):
        self.actor = actor
        self.corrector = corrector
        self.world_model = world_model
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
        self.corrector.eval()
        self.world_model.eval()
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

                hidden_state = Utils.init_hidden_state(
                    len(predators), self.actor.hidden_dim, device=self.device
                )
                rnn_mask = Utils.init_rnn_mask(
                    len(predators), 1, device=self.device
                )
                world_model_h, world_model_z = self.world_model.initial_state(
                    1, len(predators), device=self.device
                )
                previous_action = torch.zeros(
                    1, len(predators), dtype=torch.long, device=self.device
                )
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
                    observation_mask = (
                        observation_utils.get_observation_mask(step_index)
                        if masking else torch.ones(
                            len(predators), 1, dtype=torch.float32, device=self.device
                        )
                    )
                    environment_obs = (
                        observation_utils.apply_sensor_failure(step_index, predator_obs)
                        if masking else predator_obs
                    )
                    world_model_h, world_model_z, prior_obs = self.world_model.infer_step(
                        world_model_h, world_model_z, previous_action,
                        environment_obs.unsqueeze(0), observation_mask,
                    )
                    if self.corrector.use_trust:
                        consensus_observations = torch.where(
                            observation_mask.bool(),
                            environment_obs,
                            prior_obs.squeeze(0),
                        )
                        target_velocities = consensus_observations[..., -2:]
                        consensus = target_velocities.mean(dim=0, keepdim=True)
                        error = ((target_velocities - consensus) ** 2).mean(dim=-1)
                        trust_score = (1 / (1 + error)).unsqueeze(0)
                    prior_obs = prior_obs * (~observation_mask.bool()).unsqueeze(0)
                    actor_obs = environment_obs
                    if correction and masking:
                        corrector_args = (
                            environment_obs.flatten().unsqueeze(0),
                            prior_obs.flatten().unsqueeze(0),
                        )
                        if self.corrector.use_trust:
                            corrector_args += (trust_score,)
                        corrected_obs = self.corrector(
                            *corrector_args
                        ).reshape_as(predator_obs)
                        actor_obs = torch.where(
                            observation_mask.bool(), predator_obs, corrected_obs
                        )

                    actions = {
                        agent: env.action_space(agent).sample()
                        for agent in env.agents
                        if agent not in predators
                    }
                    if action_mode == "random":
                        actions.update({
                            agent: env.action_space(agent).sample() for agent in predators
                        })
                        previous_action = torch.tensor(
                            [[actions[agent] for agent in predators]],
                            dtype=torch.long, device=self.device,
                        )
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
                        previous_action = predator_actions.unsqueeze(0)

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
