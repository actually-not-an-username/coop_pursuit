import numpy as np
import torch

from buffers.RolloutBuffer import RolloutBuffer
from policies.Actor import Actor
from policies.CorrectionBlock import CorrectionBlock
from policies.Critic import Critic
from utils import Utils
from utils.ObservationUtils import ObservationUtils
from utils.RewardUtils import RewardUtils

import os
from dotenv import load_dotenv

# Configuration
load_dotenv("config.env")

HIDDEN_DIM = int(os.getenv("HIDDEN_DIM", np.nan))
MAX_STEPS = int(os.getenv("MAX_STEPS", np.nan))
RENDER = os.getenv("RENDER", "False").strip().lower() == "true"


class EpisodeRunner:
    def __init__(self,
                 env,
                 actor: Actor,
                 critic: Critic,
                 corrector: CorrectionBlock,
                 device: torch.device,
                 ):
        self.env = env
        self.actor = actor
        self.critic = critic
        self.corrector = corrector
        self.device = device

    def run_episode(self,
                    episode_seed: int,
                    buffer: RolloutBuffer) -> dict:
        """Run one episode and return the cumulative mean predator reward."""
        steps = 0
        capture_step = None
        observations, predator_agents, prey_agents = self._reset_episode(episode_seed)
        episode_reward = 0.0
        actor_hidden_states, actor_rnn_mask, critic_hidden_states, critic_rnn_mask = (
            self._initialize_hidden_states(predator_agents, buffer)
        )
        observation_utils = ObservationUtils(predator_agents, self.device)

        for step in range(MAX_STEPS):
            # The parallel environment updates env.agents after each step.
            if not self.env.agents:
                break

            predator_obs, actor_obs, obs_mask = self._get_actor_observations(
                step, observations, predator_agents, observation_utils
            )
            (actions, global_state, predator_actions, log_proba, next_actor_hidden,
             value, next_critic_hidden) = self._select_actions(
                actor_obs, predator_agents, actor_hidden_states, actor_rnn_mask,
                critic_hidden_states, critic_rnn_mask,
            )
            (next_observations, team_reward, episode_done, capture_step,
             next_actor_rnn_mask, next_critic_rnn_mask, next_actor_obs, next_state) = self._step_environment(
                actions, predator_agents, prey_agents, step, capture_step, predator_obs
            )
            episode_reward += team_reward

            self._store_transition(
                buffer, predator_obs, actor_obs, global_state, actor_hidden_states,
                critic_hidden_states, predator_actions, log_proba, value, team_reward,
                next_actor_obs, next_state, next_actor_hidden, next_critic_hidden,
                next_actor_rnn_mask, next_critic_rnn_mask, obs_mask,
            )

            # Update the status
            actor_hidden_states = next_actor_hidden
            actor_rnn_mask = next_actor_rnn_mask
            critic_hidden_states = next_critic_hidden
            critic_rnn_mask = next_critic_rnn_mask
            observations = next_observations
            steps += 1

            if RENDER:
                self.env.render()

            if episode_done:
                break

        with torch.no_grad():
            final_state = torch.as_tensor(self.env.state(), dtype=torch.float32).unsqueeze(0).to(self.device)
            value, _ = self.critic(final_state, critic_hidden_states, critic_rnn_mask)
            buffer.compute_return_and_advantages(value)

        return {
            "steps": steps,
            "rewards": episode_reward,
            "captured": capture_step is not None,
            "capture_step": capture_step,
        }

    def _reset_episode(self, episode_seed: int):
        """Reset the environment and seed its action spaces for this episode."""
        observations, _ = self.env.reset(seed=episode_seed)
        predator_agents = []
        prey_agents = []
        for agent_index, agent in enumerate(self.env.possible_agents):
            self.env.action_space(agent).seed(episode_seed + agent_index + 1)
            if "adversary" in agent:
                predator_agents.append(agent)
            else:
                prey_agents.append(agent)
        return observations, predator_agents, prey_agents

    @staticmethod
    def _initialize_hidden_states(predator_agents, buffer: RolloutBuffer):
        """Initialize actor and critic recurrent state and masks."""
        actor_hidden_states = Utils.init_hidden_state(len(predator_agents), HIDDEN_DIM)
        actor_rnn_mask = Utils.init_rnn_mask(len(predator_agents), 1)
        buffer.actor_rnn_masks[0].copy_(actor_rnn_mask)
        critic_hidden_states = Utils.init_hidden_state(1, HIDDEN_DIM)
        critic_rnn_mask = Utils.init_rnn_mask(1, 1)
        buffer.critic_rnn_masks[0].copy_(critic_rnn_mask)
        return actor_hidden_states, actor_rnn_mask, critic_hidden_states, critic_rnn_mask

    def _get_actor_observations(self, step, observations, predator_agents, observation_utils):
        """Build raw and corrected actor observations for the current step."""
        predator_obs = np.stack([observations[agent] for agent in predator_agents])
        predator_obs = torch.from_numpy(predator_obs).float().to(self.device)
        actor_obs = predator_obs
        with torch.no_grad():
            obs_mask = observation_utils.get_observation_mask(step)
            if not obs_mask.all():
                environment_obs = observation_utils.apply_sensor_failure(step, predator_obs)
                corrected_obs = self.corrector(
                    environment_obs.flatten().unsqueeze(0),
                    predator_obs.flatten().unsqueeze(0)
                ).reshape_as(predator_obs)
                actor_obs = torch.where(obs_mask.bool(), predator_obs, corrected_obs)
        return predator_obs, actor_obs, obs_mask

    def _select_actions(self, actor_obs, predator_agents, actor_hidden_states, actor_rnn_mask,
                        critic_hidden_states, critic_rnn_mask):
        """Sample default actions, then replace predator actions with actor output."""
        actions = {agent: self.env.action_space(agent).sample() for agent in self.env.agents}
        global_state = self.env.state()
        global_state = torch.as_tensor(global_state, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            predator_actions, log_proba, next_actor_hidden = self.actor.act(
                actor_obs, actor_hidden_states, actor_rnn_mask
            )
            value, next_critic_hidden = self.critic(
                global_state, critic_hidden_states, critic_rnn_mask
            )
        for i, agent in enumerate(predator_agents):
            actions[agent] = int(predator_actions[i].item())
        return (actions, global_state, predator_actions, log_proba, next_actor_hidden,
                value, next_critic_hidden)

    def _step_environment(self, actions, predator_agents, prey_agents, step,
                          capture_step, predator_obs):
        """Advance the environment and derive episode and recurrent masks."""
        next_observations, rewards, terminations, truncations, _ = self.env.step(actions)
        if capture_step is None and all(terminations.get(agent, False) for agent in prey_agents):
            capture_step = step + 1
        team_reward = RewardUtils.compute_team_reward(
            self.env.unwrapped.world.agents, rewards, self.device
        )
        episode_done = all(
            terminations.get(agent, False) or truncations.get(agent, False)
            for agent in predator_agents
        )
        if episode_done:
            mask_value = 0.0
            next_actor_obs = torch.zeros_like(predator_obs)
            next_state = torch.zeros_like(
                torch.tensor(self.env.state(), dtype=torch.float32, device=self.device)
            )
        else:
            mask_value = 1.0
            next_actor_obs = torch.stack([
                torch.as_tensor(next_observations[agent], dtype=torch.float32, device=self.device)
                for agent in predator_agents
            ])
            next_state = torch.as_tensor(self.env.state(), dtype=torch.float32, device=self.device)
        next_actor_rnn_mask = torch.full(
            (len(predator_agents), 1), mask_value, dtype=torch.float32
        ).to(self.device)
        next_critic_rnn_mask = torch.full((1, 1), mask_value, dtype=torch.float32).to(self.device)
        return (next_observations, team_reward, episode_done, capture_step,
                next_actor_rnn_mask, next_critic_rnn_mask, next_actor_obs, next_state)

    @staticmethod
    def _store_transition(buffer, predator_obs, actor_obs, global_state,
                          actor_hidden_states, critic_hidden_states, predator_actions,
                          log_proba, value, team_reward, next_actor_obs, next_state,
                          next_actor_hidden, next_critic_hidden, next_actor_rnn_mask,
                          next_critic_rnn_mask, obs_mask):
        """Store the current transition in the rollout buffer."""
        buffer.insert(
            predator_obs, actor_obs, global_state.squeeze(0), actor_hidden_states,
            critic_hidden_states, predator_actions, log_proba, value.squeeze(), team_reward,
            next_actor_obs, next_state, next_actor_hidden, next_critic_hidden,
            next_actor_rnn_mask, next_critic_rnn_mask, obs_mask, None, None,
        )
