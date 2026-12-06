"""RMIO observation pipeline under the MAPPO-experiment blackout rules.

Used by both training (EpisodeRunner) and evaluation (Evaluation), so the actor sees exactly the
same kind of input in both.

Per step:
  1. The world model / corrector see a blind pursuer's observation as fully lost (all zeros,
     observation mask 0), which is how they are trained (WorldModelTrainer, CorrectionTrainer).
  2. The world model advances; its dynamics-only prior estimates the blind pursuers' observations.
  3. The corrector fuses the real observations of the sighted pursuers with that prior.
  4. Blind pursuers' actor input = corrected observation, with the true own velocity/position
     put back (keep_proprioception), plus the blind flag (blind_flag).

With correction=False the actor gets exactly what the masked-MAPPO actor gets
(BlackoutApplier.actor_inputs: zero/hold fill, own velocity/position kept, blind flag).

Trust (CONFIG.trust_mode, computed before the sighted pursuers' priors are zeroed, as in the trust
branches' EpisodeRunner / EpisodeEvaluator):
  oracle    : trust = 1 / (1 + mean((prior - TRUE observation)^2)) per pursuer. Reads ground truth
              for blind pursuers -> upper bound only, not deployable as implemented.
  consensus : trust = 1 / (1 + squared deviation of the pursuer's prey-velocity estimate from the team
              average); sighted pursuers use their real observation, blind ones only the prior.
"""
from __future__ import annotations

import numpy as np
import torch

from policies.CorrectionBlock import CorrectionBlock
from policies.WorldModel import WorldModel
from utils.Blackout import PROPRIO_DIMS, BlackoutApplier
from utils.Config import CONFIG


class RmioObserver:
    def __init__(self, world_model: WorldModel, corrector: CorrectionBlock,
                 applier: BlackoutApplier, num_pursuers: int, device: torch.device,
                 correction: bool = True):
        self.world_model = world_model
        self.corrector = corrector
        self.applier = applier
        self.num_pursuers = num_pursuers
        self.device = device
        self.correction = correction
        self.h, self.z = world_model.initial_state(1, num_pursuers, device=device)
        self.previous_action = torch.zeros(1, num_pursuers, dtype=torch.long, device=device)
        self.last_trust: torch.Tensor | None = None   # [1, N], for diagnostics

    @torch.no_grad()
    def observe(self, raw_obs: np.ndarray, step: int):
        """raw_obs: [N, obs_dim] true observations.

        Returns (actor_obs [N, actor_obs_dim], true_obs [N, obs_dim], obs_mask [N, 1]),
        obs_mask in the RMIO convention: 1 = observed, 0 = blind.
        """
        true_obs = torch.as_tensor(raw_obs, dtype=torch.float32, device=self.device)
        blind = torch.as_tensor(self.applier.blind_mask(step, self.num_pursuers),
                                device=self.device).unsqueeze(-1)
        obs_mask = 1.0 - blind
        model_obs = true_obs * obs_mask

        # The world model runs every step (also without a blackout) so its latent is warm
        # when a blackout begins.
        self.h, self.z, prior_obs = self.world_model.infer_step(
            self.h, self.z, self.previous_action, model_obs.unsqueeze(0), obs_mask)

        # Always called: it also keeps BlackoutApplier's last-seen memory (hold fill) up to date.
        baseline = torch.as_tensor(self.applier.actor_inputs(raw_obs, step),
                                   dtype=torch.float32, device=self.device)
        if not self.correction or not bool(blind.any()):
            return baseline, true_obs, obs_mask

        trust = self.trust(prior_obs.squeeze(0), true_obs, model_obs, obs_mask)
        self.last_trust = trust
        prior_obs = prior_obs * blind.unsqueeze(0)
        corrector_args = (model_obs.flatten().unsqueeze(0), prior_obs.flatten().unsqueeze(0))
        if trust is not None:
            corrector_args += (trust,)
        corrected = self.corrector(*corrector_args).reshape_as(true_obs)
        if CONFIG.keep_proprioception:
            corrected[:, :PROPRIO_DIMS] = true_obs[:, :PROPRIO_DIMS]
        fused = torch.where(obs_mask.bool(), true_obs, corrected)

        actor_obs = baseline.clone()
        actor_obs[:, :fused.shape[1]] = fused   # blind-flag column (if any) stays as is
        return actor_obs, true_obs, obs_mask

    @staticmethod
    def trust(prior_obs: torch.Tensor, true_obs: torch.Tensor, model_obs: torch.Tensor,
              obs_mask: torch.Tensor) -> torch.Tensor | None:
        """Per-pursuer trust scores [1, N] (None for plain RMIO). All inputs [N, obs_dim] / [N, 1]."""
        if CONFIG.trust_mode == "none":
            return None
        if CONFIG.trust_mode == "oracle":
            # Ground truth (true_obs) for blind pursuers: deliberate, see module docstring.
            error = ((prior_obs - true_obs) ** 2).mean(dim=-1)
        else:
            # model_obs = true observation for sighted pursuers, zeros for blind ones (never their truth)
            consensus_obs = torch.where(obs_mask.bool(), model_obs, prior_obs)
            target_velocities = consensus_obs[..., -2:]
            consensus = target_velocities.mean(dim=0, keepdim=True)
            error = ((target_velocities - consensus) ** 2).mean(dim=-1)
        return (1 / (1 + error)).unsqueeze(0)

    def record_actions(self, actions: torch.Tensor) -> None:
        """Pursuer actions taken this step: the world model's action input for the next step."""
        self.previous_action = actions.reshape(1, self.num_pursuers).long().to(self.device)
