import numpy as np
import os
import torch
from dotenv import load_dotenv

# Configuration
load_dotenv("config.env")

MAX_STEPS = int(os.getenv("MAX_STEPS", np.nan))
TEST_OBSERVATION_FAILURE_STEPS = int(os.getenv("TEST_OBSERVATION_FAILURE_STEPS", np.nan))


class ObservationUtils:
    def __init__(self, predators, device):
        # we need this number quite a few times so instead of calling len each time just call once and reuse
        n_predators = len(predators)

        if n_predators == 0:
            raise ValueError("No predators found")
        if np.isnan(MAX_STEPS) or MAX_STEPS < 0:
            raise ValueError("Invalid Maximum steps")
        if np.isnan(TEST_OBSERVATION_FAILURE_STEPS):
            raise ValueError("Invalid test observation failure steps")

        self.failure_duration = min(TEST_OBSERVATION_FAILURE_STEPS, MAX_STEPS)

        if self.failure_duration < 0:
            raise ValueError("Failure duration out of range")

        self.starting_sensor_loss_step = np.random.randint(0, MAX_STEPS - self.failure_duration + 1)

        self.failure_obs_mask = torch.ones(n_predators, 1, dtype=torch.float32, device=device)
        self.the_chosen = np.random.randint(0, n_predators)

        idx = torch.arange(n_predators, device=device)
        self.blind_agents = idx != self.the_chosen
        self.failure_obs_mask[self.blind_agents] = 0

    def _is_failure_active(self, step):
        return self.starting_sensor_loss_step <= step < (
                    self.starting_sensor_loss_step + self.failure_duration)

    def get_observation_mask(self, step):
        if self._is_failure_active(step):
            return self.failure_obs_mask

        return torch.ones_like(self.failure_obs_mask)

    def apply_sensor_failure(self, step, raw_observations):
        observations = raw_observations.clone()

        if self._is_failure_active(step):
            observations[self.blind_agents] = 0.0

        return observations
