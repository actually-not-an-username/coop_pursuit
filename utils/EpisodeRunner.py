"""One RMIO training episode under the MAPPO-experiment protocol (prey, seeding, blackouts)."""
from __future__ import annotations

import numpy as np
import torch

from buffers.RolloutBuffer import RolloutBuffer
from policies.Actor import Actor
from policies.CorrectionBlock import CorrectionBlock
from policies.Critic import Critic
from policies.WorldModel import WorldModel
from utils import Utils
from utils.Blackout import BlackoutApplier, random_training_blackout
from utils.Config import CONFIG
from utils.EnvUtils import seed_action_spaces, split_agents
from utils.Prey import prey_actions, prey_rng
from utils.RewardUtils import RewardUtils
from utils.RmioObserver import RmioObserver


def critic_state(env, applier: BlackoutApplier, step: int, num_pursuers: int) -> np.ndarray:
    """Global state for the centralized critic; with critic_blind_mask, append who is blind.

    The mask goes at the END, so the world model can recover the plain env state as
    state[:, :world_model.state_dim] (see WorldModelTrainer).
    """
    state = np.asarray(env.state(), dtype=np.float32)
    if CONFIG.critic_blind_mask:
        state = np.concatenate([state, applier.blind_mask(step, num_pursuers)])
    return state


class EpisodeRunner:
    def __init__(self, env, actor: Actor, critic: Critic, corrector: CorrectionBlock,
                 world_model: WorldModel, device: torch.device):
        self.env = env
        self.actor = actor
        self.critic = critic
        self.corrector = corrector
        self.world_model = world_model
        self.device = device

    def run_episode(self, episode_seed: int, buffer: RolloutBuffer) -> dict:
        """Collect one training episode into ``buffer`` and return its summary."""
        self.world_model.eval()
        self.corrector.eval()
        env, device = self.env, self.device

        observations, _ = env.reset(seed=episode_seed)
        seed_action_spaces(env, episode_seed)
        predators, prey_agents = split_agents(env)
        n = len(predators)
        rng = prey_rng(episode_seed)
        applier = BlackoutApplier(random_training_blackout(episode_seed, n)
                                  if CONFIG.masked_training else None)
        observer = RmioObserver(self.world_model, self.corrector, applier, n, device)

        actor_hidden = Utils.init_hidden_state(n, CONFIG.hidden_dim, device=device)
        actor_rnn_mask = Utils.init_rnn_mask(n, 1, device=device)
        buffer.actor_rnn_masks[0].copy_(actor_rnn_mask)
        critic_hidden = Utils.init_hidden_state(1, CONFIG.hidden_dim, device=device)
        critic_rnn_mask = Utils.init_rnn_mask(1, 1, device=device)
        buffer.critic_rnn_masks[0].copy_(critic_rnn_mask)

        episode_reward = 0.0
        steps = 0
        capture_step = None

        for step in range(CONFIG.max_steps):
            if not env.agents:
                break

            raw_obs = np.stack([observations[agent] for agent in predators])
            actor_obs, true_obs, obs_mask = observer.observe(raw_obs, step)
            global_state = torch.as_tensor(critic_state(env, applier, step, n),
                                           dtype=torch.float32, device=device).unsqueeze(0)

            with torch.no_grad():
                predator_actions, log_proba, next_actor_hidden = self.actor.act(
                    actor_obs, actor_hidden, actor_rnn_mask)
                value, next_critic_hidden = self.critic(global_state, critic_hidden, critic_rnn_mask)
            observer.record_actions(predator_actions)

            actions = prey_actions(env, prey_agents, rng)
            for i, agent in enumerate(predators):
                actions[agent] = int(predator_actions[i].item())

            next_observations, rewards, terminations, truncations, _ = env.step(actions)
            if capture_step is None and all(terminations.get(a, False) for a in prey_agents):
                capture_step = step + 1

            team_reward = RewardUtils.compute_team_reward(env.unwrapped.world.agents, rewards, device)
            done = all(terminations.get(a, False) or truncations.get(a, False) for a in predators)
            continuation = 0.0 if done else 1.0

            if done:
                next_true_obs = torch.zeros_like(true_obs)
                next_state = torch.zeros_like(global_state.squeeze(0))
            else:
                next_true_obs = torch.as_tensor(
                    np.stack([next_observations[a] for a in predators]),
                    dtype=torch.float32, device=device)
                next_state = torch.as_tensor(critic_state(env, applier, step + 1, n),
                                             dtype=torch.float32, device=device)
            next_actor_rnn_mask = torch.full((n, 1), continuation, dtype=torch.float32, device=device)
            next_critic_rnn_mask = torch.full((1, 1), continuation, dtype=torch.float32, device=device)

            buffer.insert(
                true_obs,                   # ground truth: world-model / corrector targets
                actor_obs,                  # what the actor acted on (PPO ratio inputs)
                global_state.squeeze(0),
                actor_hidden,
                critic_hidden,
                predator_actions,
                log_proba,
                value.squeeze(),
                team_reward,
                next_true_obs,
                next_state,
                next_actor_hidden,
                next_critic_hidden,
                next_actor_rnn_mask,
                next_critic_rnn_mask,
                obs_mask,
                continuation,
            )

            observations = next_observations
            actor_hidden, actor_rnn_mask = next_actor_hidden, next_actor_rnn_mask
            critic_hidden, critic_rnn_mask = next_critic_hidden, next_critic_rnn_mask
            episode_reward += team_reward
            steps += 1

            if CONFIG.render:
                env.render()
            if done:
                break

        with torch.no_grad():
            final_state = torch.as_tensor(critic_state(env, applier, steps, n),
                                          dtype=torch.float32, device=device).unsqueeze(0)
            value, _ = self.critic(final_state, critic_hidden, critic_rnn_mask)
        buffer.compute_return_and_advantages(value)

        return {
            "steps": steps,
            "rewards": episode_reward,
            "captured": capture_step is not None,
            "capture_step": capture_step,
        }
