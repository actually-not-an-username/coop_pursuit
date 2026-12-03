from torch.optim import Optimizer

from buffers import RolloutBuffer
from policies.WorldModel import WorldModel


class WorldModelTrainer:
    def __init__(
            self,
            world_model: WorldModel,
            optimizer: Optimizer,
            observation_coef=1.0,
            reward_coef=1.0,
            continuation_coef=1.0,
            state_coef=1.0,
            kl_coef=1.0,
            max_grad_norm=100.0,
    ):
        self.world_model = world_model
        self.optimizer = optimizer
        self.observation_coef = observation_coef
        self.reward_coef = reward_coef
        self.continuation_coef = continuation_coef
        self.state_coef = state_coef
        self.kl_coef = kl_coef
        self.max_grad_norm = max_grad_norm

        pass

    def compute_losses(self, buffer: RolloutBuffer):
        pass

    def update(self, buffers: [RolloutBuffer]):
        pass
