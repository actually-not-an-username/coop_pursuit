import os

import torch
from torch import nn
from pathlib import Path

def get_torch_device() -> torch.device:
    """Select the best available PyTorch device.
    CUDA_VISIBLE_DEVICES=-1 (set by the experiment launchers) means CPU only, also on Apple MPS."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() == "-1":
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def init_orthogonal_layer(layer, gain: int|float =1):
    """
       W <- orthogonal matrix * gain
       b <- 0
    """
    nn.init.orthogonal_(layer.weight, gain=gain)

    if layer.bias is not None:
        nn.init.constant_(layer.bias, 0)

    return layer

def create_mlp_layers(input_dim, hidden_dimension, num_intermediate_layers=1):
    add_intermediate_layer = lambda: nn.Sequential(init_orthogonal_layer(nn.Linear(hidden_dimension, hidden_dimension),
                                                                         gain=nn.init.calculate_gain('relu')),
                                                   nn.ReLU(),
                                                   nn.LayerNorm(hidden_dimension))

    return nn.Sequential(
        init_orthogonal_layer(nn.Linear(input_dim, hidden_dimension), nn.init.calculate_gain('relu')),
        nn.ReLU(),
        nn.LayerNorm(hidden_dimension),
        *(add_intermediate_layer() for _ in range(num_intermediate_layers)),
    )

def init_hidden_state(batch_size, hidden_dimension, recurrent_layers=1, device=None):
    # format as [B (batch size), L (layers), H (hidden dimensions)] due to RNN Layer requirements
    if device is None:
        device = get_torch_device()
    return torch.zeros(
        batch_size, recurrent_layers, hidden_dimension, device=device
    )

def init_rnn_mask(batch_size, mask_dimension, num_agents: int = 0, device=None):
    if device is None:
        device = get_torch_device()

    if num_agents > 0:
        return torch.zeros(batch_size, num_agents, mask_dimension, device=device)

    return torch.zeros(batch_size, mask_dimension, device=device)

def update_linear_schedule(optimizer, epoch, total_num_epochs, initial_lr):
    """Decreases the learning rate linearly"""
    lr = initial_lr - (initial_lr * (epoch / float(total_num_epochs)))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def save_checkpoint(checkpoint_path: Path, checkpoint: dict) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, checkpoint_path)

def load_checkpoint(checkpoint_path: Path, device: torch.device) -> dict:
    return torch.load(checkpoint_path, map_location=device)