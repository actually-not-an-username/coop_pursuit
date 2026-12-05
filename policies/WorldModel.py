import torch
import torch.distributions as D
import torch.nn as nn
import torch.nn.functional as F
import utils.Utils as Utils

import os
from dotenv import load_dotenv

# Configuration
load_dotenv("config.env")


class CommunicationBlock(nn.Module):
    def __init__(self,
                 stochastic_dim: int,
                 action_dim: int,
                 embed_dim: int,
                 num_heads: int = 4,
                 num_layers: int = 2, ):
        super().__init__()

        self.action_dim = action_dim

        # Encode inputs
        self.input_proj = nn.Linear(
            stochastic_dim + action_dim,
            embed_dim
        )

        fnn_multiplier = int(os.getenv("FNN_MULTIPLIER", 4))

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=fnn_multiplier * embed_dim,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )

        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=num_layers
        )

    def forward(self, z, action):
        action_one_hot = F.one_hot(action, num_classes=self.action_dim).float()
        x = torch.cat([z, action_one_hot], dim=-1)
        x = self.input_proj(x)

        # Attention across agents
        return self.transformer(x)


class WorldModel(nn.Module):
    def __init__(
            self,
            obs_dim: int,
            action_dim: int,
            embed_dim: int,
            state_dim: int,
            deterministic_dim: int,
            stochastic_dim: int,
            num_heads: int = 4,
    ):
        super().__init__()

        # By default, an adversary observation is (16,) but it does scale with the number of agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.deterministic_dim = deterministic_dim
        self.stochastic_dim = stochastic_dim
        self.state_dim = state_dim

        # Encode observations
        self.encoder = Utils.create_mlp_layers(obs_dim, embed_dim, 2)

        # agent communication block (it shares info between agent observations)
        self.communication_block = CommunicationBlock(stochastic_dim, action_dim, embed_dim, num_heads)

        # Recurrent dynamics - This is GRUCell because it processes a single time
        # step rather than the complete sequence GRU
        self.gru = nn.GRUCell(embed_dim, deterministic_dim)

        # Prior p(z_t | h_t), posterior q(z_t | h_t, o_t).
        # Predict stochastic prior
        self.prior = Utils.create_mlp_layers(deterministic_dim, 2 * stochastic_dim, 2)
        # Infer stochastic posterior
        self.posterior = Utils.create_mlp_layers(deterministic_dim + embed_dim, 2 * stochastic_dim, 2)

        team_latent_dim = deterministic_dim + stochastic_dim

        # Predict observations observations
        self.observation_head = Utils.create_mlp_layers(team_latent_dim, 2 * obs_dim, 2)

        # Predict rewards
        self.reward_head = Utils.create_mlp_layers(team_latent_dim, 2, 2)

        # Predict episode continuation
        self.continue_head = Utils.create_mlp_layers(team_latent_dim, 1, 2)

        # global state prediction -> imagined transitions can train the same centralized critic as real data.
        self.state_head = Utils.create_mlp_layers(team_latent_dim, 2 * state_dim, 2)

    def initial_state(self, batch_size, num_agents, device=None):
        # Keep latent states on the same device as the model instead of
        # re-resolving the global default device.
        if device is None:
            device = next(self.parameters()).device
        h = Utils.init_rnn_mask(
            batch_size, self.deterministic_dim, num_agents, device=device
        )
        z = Utils.init_rnn_mask(
            batch_size, self.stochastic_dim, num_agents, device=device
        )
        return h, z

    @staticmethod
    def get_dist(params):
        mean, raw_std = params.chunk(2, dim=-1)
        std = F.softplus(raw_std) + 0.1
        std = torch.clamp(std, max=10.0) # avoid predicting variances too big
        return D.Normal(mean, std)

    def recurrent_step(self, h, z, action, ):
        batch_size, num_agents, _ = z.shape

        e = self.communication_block(z, action)
        h_new = self.gru(e.reshape(batch_size * num_agents, -1), h.reshape(batch_size * num_agents, -1))

        return h_new.reshape(batch_size, num_agents, self.deterministic_dim)

    def _get_observation_distributions(self, h, z, action, obs):
        # Advance deterministic state
        h = self.recurrent_step(h, z, action)

        # Prior: dynamics-only prediction
        prior_dist = self.get_dist(self.prior(h))

        # Posterior: observation-conditioned inference
        # Encode current observation
        obs_embed = self.encoder(obs)
        posterior_dist = self.get_dist(
            self.posterior(torch.cat([h, obs_embed], dim=-1))
        )

        return h, prior_dist, posterior_dist

    @staticmethod
    def _get_observation_mask(obs_mask, h):
        return obs_mask.bool().reshape(h.shape[0], h.shape[1], 1)

    def observe_step(self, h, z, action, obs, obs_mask):
        h, prior_dist, posterior_dist = self._get_observation_distributions(
            h, z, action, obs
        )

        # since not all agents lose observations we would need z sampled from both prior and posterior
        z_prior = prior_dist.rsample()
        z_posterior = posterior_dist.rsample()

        # agents with observation -> posterior, blind agents -> prior
        z = torch.where(
            self._get_observation_mask(obs_mask, h), z_posterior, z_prior
        )

        return h, z, prior_dist, posterior_dist

    def infer_step(self, h, z, action, obs, obs_mask):
        h, prior_dist, posterior_dist = self._get_observation_distributions(
            h, z, action, obs
        )

        # Similar to training but instead of sampling
        # from the distributions get the mean to make it deterministic
        z_prior = prior_dist.mean
        z_posterior = posterior_dist.mean

        z = torch.where(
            self._get_observation_mask(obs_mask, h),
            z_posterior,
            z_prior,
        )

        # Decode the dynamics-only prior so estimates for blind agents do not
        # depend on their masked observation through the posterior encoder.
        obs_dist, _, _, _ = self.predict(h, prior_dist.mean)
        return h, z, obs_dist.mean

    def imagine_step(self, h, z, action):
        # No observation is provided
        h = self.recurrent_step(h, z, action)

        prior_dist = self.get_dist(self.prior(h))
        z = prior_dist.rsample()

        return h, z, prior_dist

    def predict(self, h, z):
        # prepare the data
        state = torch.cat([h, z], dim=-1)
        # using the average for the latent dimension can bring some information loss but we're ok with that for now
        team_latent = torch.cat([h.mean(dim=1), z.mean(dim=1)], dim=-1)

        # predictions
        # observations are predicted per agent
        obs_dist = self.get_dist(self.observation_head(state))

        # Calculate the state, reward and continuation dimension distribution
        # using the team latent space the reason is that there is just one global reward and one global state
        reward_dist = self.get_dist(self.reward_head(team_latent))
        state_dist = self.get_dist(self.state_head(team_latent))
        continuation_logits = self.continue_head(team_latent)

        return obs_dist, reward_dist, state_dist, continuation_logits
