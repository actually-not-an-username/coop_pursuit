import os
from dataclasses import dataclass

import numpy as np
import torch
from dotenv import load_dotenv

from buffers.RolloutBuffer import RolloutBuffer
from policies.Actor import Actor
from policies.CorrectionBlock import CorrectionBlock
from policies.Critic import Critic
from policies.WorldModel import WorldModel
from utils import Utils
from utils.ObservationUtils import ObservationUtils
from utils.RewardUtils import RewardUtils

load_dotenv("config.env")

HIDDEN_DIM = int(os.getenv("HIDDEN_DIM", np.nan))
MAX_STEPS = int(os.getenv("MAX_STEPS", np.nan))
RENDER = os.getenv("RENDER", "False").strip().lower() == "true"


@dataclass
class ActionSelection:
    actions: dict
    global_state: torch.Tensor
    predator_actions: torch.Tensor
    log_probabilities: torch.Tensor
    value: torch.Tensor
    next_actor_hidden: torch.Tensor
    next_critic_hidden: torch.Tensor


@dataclass
class EnvironmentStep:
    observations: dict
    reward: float
    done: bool
    actor_observation: torch.Tensor
    state: torch.Tensor
    actor_mask: torch.Tensor
    critic_mask: torch.Tensor
    continuation: float


class EpisodeRunner:
    def __init__(self,
                 env,
                 actor: Actor,
                 critic: Critic,
                 corrector: CorrectionBlock,
                 world_model: WorldModel,
                 device: torch.device):
        self.env = env
        self.actor = actor
        self.critic = critic
        self.corrector = corrector
        self.world_model = world_model
        self.device = device

        # These fields describe the episode currently being run. They are reset
        # by _reset_episode because the runner is reused across training episodes.
        self.observations = None
        self.predator_agents = []
        self.prey_agents = []
        self.observation_utils = None
        self.actor_hidden_states = None
        self.actor_rnn_mask = None
        self.critic_hidden_states = None
        self.critic_rnn_mask = None
        self.world_model_h = None
        self.world_model_z = None
        self.world_model_previous_action = None
        self.episode_reward = 0.0
        self.steps = 0
        self.capture_step = None

    def run_episode(self, episode_seed: int, buffer: RolloutBuffer) -> dict:
        """Run one episode and return its summary."""
        self.world_model.eval()
        self.corrector.eval()
        self._reset_episode(episode_seed)
        self._initialize_hidden_states(buffer)

        for step in range(MAX_STEPS):
            if not self.env.agents:
                break

            predator_obs, actor_obs, obs_mask = self._get_actor_observations(step)
            selection = self._select_actions(actor_obs)
            result = self._step_environment(selection.actions, step, predator_obs)
            self._store_transition(buffer, selection, result, predator_obs, actor_obs, obs_mask)
            self._advance_episode(selection, result)

            if RENDER:
                self.env.render()
            if result.done:
                break

        self._finish_returns(buffer)
        return {
            "steps": self.steps,
            "rewards": self.episode_reward,
            "captured": self.capture_step is not None,
            "capture_step": self.capture_step,
        }

    def _reset_episode(self, episode_seed: int) -> None:
        self.observations, _ = self.env.reset(seed=episode_seed)
        self.predator_agents = []
        self.prey_agents = []
        for agent_index, agent in enumerate(self.env.possible_agents):
            self.env.action_space(agent).seed(episode_seed + agent_index + 1)
            agents = self.predator_agents if "adversary" in agent else self.prey_agents
            agents.append(agent)

        self.observation_utils = ObservationUtils(self.predator_agents, self.device)
        self.episode_reward = 0.0
        self.steps = 0
        self.capture_step = None

    def _initialize_hidden_states(self, buffer: RolloutBuffer) -> None:
        self.actor_hidden_states = Utils.init_hidden_state(
            len(self.predator_agents), HIDDEN_DIM, device=self.device
        )
        self.actor_rnn_mask = Utils.init_rnn_mask(
            len(self.predator_agents), 1, device=self.device
        )
        buffer.actor_rnn_masks[0].copy_(self.actor_rnn_mask)

        self.critic_hidden_states = Utils.init_hidden_state(
            1, HIDDEN_DIM, device=self.device
        )
        self.critic_rnn_mask = Utils.init_rnn_mask(1, 1, device=self.device)
        buffer.critic_rnn_masks[0].copy_(self.critic_rnn_mask)
        self.world_model_h, self.world_model_z = self.world_model.initial_state(
            1, len(self.predator_agents), device=self.device
        )
        self.world_model_previous_action = torch.zeros(
            1, len(self.predator_agents), dtype=torch.long, device=self.device
        )

    def _get_actor_observations(self, step: int):
        raw_observations = np.stack([
            self.observations[agent] for agent in self.predator_agents
        ])
        predator_obs = torch.as_tensor(
            raw_observations, dtype=torch.float32, device=self.device
        )
        obs_mask = self.observation_utils.get_observation_mask(step)
        environment_obs = self.observation_utils.apply_sensor_failure(step, predator_obs)
        with torch.no_grad():
            self.world_model_h, self.world_model_z, prior_obs = self.world_model.infer_step(
                self.world_model_h,
                self.world_model_z,
                self.world_model_previous_action,
                environment_obs.unsqueeze(0),
                obs_mask,
            )
            if self.corrector.use_trust:
                consensus_observations = torch.where(
                    obs_mask.bool(),
                    environment_obs,
                    prior_obs.squeeze(0),
                )
                target_velocities = consensus_observations[..., -2:]
                consensus = target_velocities.mean(dim=0, keepdim=True)
                error = ((target_velocities - consensus) ** 2).mean(dim=-1)
                trust_score = (1 / (1 + error)).unsqueeze(0)
            prior_obs = prior_obs * (~obs_mask.bool()).unsqueeze(0)
            corrector_args = (
                environment_obs.flatten().unsqueeze(0),
                prior_obs.flatten().unsqueeze(0),
            )
            if self.corrector.use_trust:
                corrector_args += (trust_score,)
            corrected_obs = self.corrector(*corrector_args).reshape_as(predator_obs)
        actor_obs = torch.where(obs_mask.bool(), predator_obs, corrected_obs)

        return predator_obs, actor_obs, obs_mask

    def _select_actions(self, actor_obs: torch.Tensor) -> ActionSelection:
        actions = {
            agent: self.env.action_space(agent).sample() for agent in self.env.agents
        }
        global_state = torch.as_tensor(
            self.env.state(), dtype=torch.float32, device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            predator_actions, log_probabilities, next_actor_hidden = self.actor.act(
                actor_obs, self.actor_hidden_states, self.actor_rnn_mask
            )
            value, next_critic_hidden = self.critic(
                global_state, self.critic_hidden_states, self.critic_rnn_mask
            )

        for index, agent in enumerate(self.predator_agents):
            actions[agent] = int(predator_actions[index].item())

        self.world_model_previous_action = predator_actions.unsqueeze(0)

        return ActionSelection(
            actions=actions,
            global_state=global_state,
            predator_actions=predator_actions,
            log_probabilities=log_probabilities,
            value=value,
            next_actor_hidden=next_actor_hidden,
            next_critic_hidden=next_critic_hidden,
        )

    def _step_environment(self, actions: dict, step: int,
                          predator_obs: torch.Tensor) -> EnvironmentStep:
        observations, rewards, terminations, truncations, _ = self.env.step(actions)
        if self.capture_step is None and all(
                terminations.get(agent, False) for agent in self.prey_agents
        ):
            self.capture_step = step + 1

        team_reward = RewardUtils.compute_team_reward(
            self.env.unwrapped.world.agents, rewards, self.device
        )
        done = all(
            terminations.get(agent, False) or truncations.get(agent, False)
            for agent in self.predator_agents
        )
        continuation = 0.0 if done else 1.0

        if done:
            next_actor_obs = torch.zeros_like(predator_obs)
            next_state = torch.zeros_like(
                torch.as_tensor(self.env.state(), dtype=torch.float32, device=self.device)
            )
        else:
            next_actor_obs = torch.stack([
                torch.as_tensor(observations[agent], dtype=torch.float32, device=self.device)
                for agent in self.predator_agents
            ])
            next_state = torch.as_tensor(
                self.env.state(), dtype=torch.float32, device=self.device
            )

        return EnvironmentStep(
            observations=observations,
            reward=team_reward,
            done=done,
            actor_observation=next_actor_obs,
            state=next_state,
            actor_mask=torch.full(
                (len(self.predator_agents), 1), continuation, dtype=torch.float32
            ).to(self.device),
            critic_mask=torch.full((1, 1), continuation, dtype=torch.float32).to(self.device),
            continuation=continuation,
        )

    def _store_transition(self, buffer: RolloutBuffer, selection: ActionSelection,
                          result: EnvironmentStep, predator_obs: torch.Tensor,
                          actor_obs: torch.Tensor, obs_mask: torch.Tensor) -> None:
        buffer.insert(
            predator_obs,
            actor_obs,
            selection.global_state.squeeze(0),
            self.actor_hidden_states,
            self.critic_hidden_states,
            selection.predator_actions,
            selection.log_probabilities,
            selection.value.squeeze(),
            result.reward,
            result.actor_observation,
            result.state,
            selection.next_actor_hidden,
            selection.next_critic_hidden,
            result.actor_mask,
            result.critic_mask,
            obs_mask,
            result.continuation,
        )

    def _advance_episode(self, selection: ActionSelection, result: EnvironmentStep) -> None:
        self.observations = result.observations
        self.actor_hidden_states = selection.next_actor_hidden
        self.actor_rnn_mask = result.actor_mask
        self.critic_hidden_states = selection.next_critic_hidden
        self.critic_rnn_mask = result.critic_mask
        self.episode_reward += result.reward
        self.steps += 1

    def _finish_returns(self, buffer: RolloutBuffer) -> None:
        final_state = torch.as_tensor(
            self.env.state(), dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            value, _ = self.critic(
                final_state, self.critic_hidden_states, self.critic_rnn_mask
            )
        buffer.compute_return_and_advantages(value)
