import torch
import torch.nn.functional as F
import numpy as np
from torch.distributions import kl_divergence
from torch.optim import Optimizer

from buffers import RolloutBuffer
from policies.WorldModel import WorldModel
from utils.RewardUtils import RewardUtils


class WorldModelTrainer:
    def __init__(
            self,
            world_model: WorldModel,
            optimizer: Optimizer,
            learning_epochs: int = 10,
            observation_coef=1.0,
            reward_coef=1.0,
            continuation_coef=1.0,
            state_coef=1.0,
            kl_coef=1.0,
            max_grad_norm=100.0,
            reward_smooth_enabled=False,
    ):
        self.world_model = world_model
        self.optimizer = optimizer
        self.observation_coef = observation_coef
        self.reward_coef = reward_coef
        self.continuation_coef = continuation_coef
        self.state_coef = state_coef
        self.kl_coef = kl_coef
        self.max_grad_norm = max_grad_norm
        self.learning_epochs = learning_epochs
        self.reward_smooth_enabled = reward_smooth_enabled

    @staticmethod
    def gaussian_nll(distribution, target):
        """
        Gaussian negative log likelihood.

        Sum over the feature dimension and average over
        the remaining dimensions.
        """
        return -distribution.log_prob(target).sum(dim=-1).mean()

    def train_episode(
            self,
            buffer: RolloutBuffer,
    ):
        # init parameters for the run
        t = buffer.step

        if t == 0:
            return None

        device = buffer.device
        num_agents = buffer.num_agents

        # The buffer keeps ground-truth observations as reconstruction targets,
        # Complete observations: [t+1, N, obs_dim]
        observations = buffer.observations[:t + 1]
        # while obs_masks records which inputs were unavailable to the agents.
        observation_masks = buffer.obs_masks[:t]

        # Actions: [t, N]
        actions = buffer.actions[:t]

        # Team rewards: [t]. Raw rewards stay untouched for PPO/GAE and
        # logging; the reward model is trained on the smoothed target.
        rewards = buffer.rewards[:t]
        if self.reward_smooth_enabled:
            reward_targets = RewardUtils.gaussian_smooth(rewards)
        else:
            reward_targets = rewards

        # Critic states [t]; drop anything appended after the env state (the critic's
        # blind mask) so the world model predicts the plain environment state.
        states = buffer.states[:t, :self.world_model.state_dim]

        # Episode continuation: [t, 1]
        continuations = buffer.continuations[:t]

        # Initialize the world model.
        h, z = self.world_model.initial_state(
            batch_size=1,
            num_agents=num_agents,
            device=device,
        )

        previous_action = torch.zeros(
            1,
            num_agents,
            dtype=torch.long,
            device=device,
        )

        observation_losses = []
        reward_losses = []
        raw_reward_losses = []
        state_losses = []
        discount_losses = []
        kl_losses = []

        for time_step in range(t):
            current_observation = observations[time_step].unsqueeze(0)
            observation_mask = observation_masks[time_step]
            model_observation = current_observation * observation_mask.unsqueeze(0)

            # Visible agents use posterior latents; blind agents advance with
            # prior latents. The full observation remains the prediction target.
            h, z, prior_dist, posterior_dist = self.world_model.observe_step(
                h,
                z,
                previous_action,
                model_observation,
                observation_mask,
            )

            # The posterior is a valid KL target only for agents with an
            # observation. For blind agents, reconstruction trains the prior
            # directly against the stored ground-truth observation.
            kl_per_agent = kl_divergence(posterior_dist, prior_dist).sum(dim=-1)
            visible = observation_mask.reshape(1, num_agents).to(kl_per_agent.dtype)
            kl = (kl_per_agent * visible).sum() / visible.sum().clamp_min(1.0)
            kl_losses.append(kl)

            # 4. Predict observation, reward, state and continuation.
            obs_dist, reward_dist, state_dist, continuation_logits = (
                self.world_model.predict(h, z)
            )

            # Observation reconstruction.
            obs_loss = self.gaussian_nll(obs_dist, current_observation, )

            # Team reward prediction (smoothed target for the reward head).
            reward_target = reward_targets[time_step].reshape(1, 1)
            raw_reward_target = rewards[time_step].reshape(1, 1)

            reward_loss = self.gaussian_nll(reward_dist, reward_target, )
            if self.reward_smooth_enabled:
                raw_reward_loss = self.gaussian_nll(reward_dist, raw_reward_target)
            else:
                raw_reward_loss = reward_loss

            # Critic input state prediction
            state = states[time_step].reshape(1, -1)

            state_loss = self.gaussian_nll(state_dist, state)

            # Discount / continuation prediction -> in RMIO paper is called L_discount
            continuation_target = continuations[time_step].reshape(1, 1)

            discount_loss = F.binary_cross_entropy_with_logits(
                continuation_logits,
                continuation_target,
            )

            # 5. Save current step loss for each target
            observation_losses.append(obs_loss)
            reward_losses.append(reward_loss)
            raw_reward_losses.append(raw_reward_loss)
            state_losses.append(state_loss)
            discount_losses.append(discount_loss)

            # 6. Select the action for the next recurrent step.
            previous_action = actions[time_step].unsqueeze(0)

        # Average over the episode.
        observation_loss = torch.stack(observation_losses).mean()
        reward_loss = torch.stack(reward_losses).mean()
        raw_reward_loss = torch.stack(raw_reward_losses).mean()
        state_loss = torch.stack(state_losses).mean()
        discount_loss = torch.stack(discount_losses).mean()
        kl_loss = torch.stack(kl_losses).mean()

        # RMIO Equation 4.
        total_loss = (
                self.observation_coef * observation_loss
                + self.reward_coef * reward_loss
                + self.state_coef * state_loss
                + self.continuation_coef * discount_loss
                + self.kl_coef * kl_loss
        )

        self.optimizer.zero_grad(set_to_none=True)

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.world_model.parameters(),
            self.max_grad_norm,
        )

        self.optimizer.step()

        return {
            "world_model_loss": total_loss.detach().item(),
            "observation_loss": observation_loss.detach().item(),
            "reward_loss": reward_loss.detach().item(),
            "raw_reward_loss": raw_reward_loss.detach().item(),
            "state_loss": state_loss.detach().item(),
            "discount_loss": discount_loss.detach().item(),
            "kl_loss": kl_loss.detach().item(),
        }

    @torch.no_grad()
    def reconstruct_observations(self, buffers: list[RolloutBuffer]) -> torch.Tensor:
        """Make causal prior reconstructions for each real rollout step."""
        self.world_model.eval()
        predictions = []

        for buffer in buffers:
            h, z = self.world_model.initial_state(
                1, buffer.num_agents, device=buffer.device
            )
            previous_action = torch.zeros(
                1, buffer.num_agents, dtype=torch.long, device=buffer.device
            )

            episode_predictions = []
            for step in range(buffer.step):
                obs = buffer.observations[step].unsqueeze(0)
                mask = torch.ones(
                    buffer.num_agents, 1, dtype=torch.float32, device=buffer.device
                )
                h, z, prior_obs = self.world_model.infer_step(
                    h, z, previous_action, obs, mask
                )
                episode_predictions.append(prior_obs.squeeze(0))
                previous_action = buffer.actions[step].unsqueeze(0)
            predictions.extend(episode_predictions)
        self.world_model.train()
        return torch.stack(predictions)

    def update(self, buffers: [RolloutBuffer]):
        if not buffers:
            raise ValueError("At least one rollout buffer is required.")

        self.world_model.train()

        final_metrics = {}

        for epoch in range(self.learning_epochs):

            shuffled_buffers = list(buffers)
            np.random.shuffle(shuffled_buffers)

            epoch_metrics = []

            for buffer in shuffled_buffers:

                metrics = self.train_episode(buffer)

                if metrics is not None:
                    epoch_metrics.append(metrics)

            if not epoch_metrics:
                raise ValueError("No valid rollout data available.")

            final_metrics = {
                key: sum(item[key] for item in epoch_metrics)
                     / len(epoch_metrics)
                for key in epoch_metrics[0]
            }

            print(
                f"  WM Epoch {epoch + 1}/{self.learning_epochs} | "
                f"Total: {final_metrics['world_model_loss']:.4f} | "
                f"Obs: {final_metrics['observation_loss']:.4f} | "
                f"Reward: {final_metrics['reward_loss']:.4f} | "
                f"Raw Reward: {final_metrics['raw_reward_loss']:.4f} | "
                f"Critic State: {final_metrics['state_loss']:.4f} | "
                f"Discount: {final_metrics['discount_loss']:.4f} | "
                f"KL: {final_metrics['kl_loss']:.4f}"
            )

        return final_metrics
