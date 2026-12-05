from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch

from policies.Actor import Actor
from policies.Critic import Critic
from policies.trainers.MAPPOTrainer import MAPPOTrainer
from policies.CorrectionBlock import CorrectionBlock
from policies.trainers.CorrectionTrainer import CorrectionTrainer
from policies.WorldModel import WorldModel
from policies.trainers.WorldModelTrainer import WorldModelTrainer
from utils import Utils
from utils.EnvUtils import get_env, set_seed
from buffers.RolloutBuffer import RolloutBuffer

import os
from dotenv import load_dotenv

from utils.EpisodeRunner import EpisodeRunner
from utils.EpisodeEvaluator import EpisodeEvaluator

# Configuration
load_dotenv("config.env")

GLOBAL_SEED = int(os.getenv("GLOBAL_SEED", np.nan))
NUM_EPISODES = int(os.getenv("NUM_EPISODES", np.nan))
ROLLOUT_EPISODES = int(os.getenv("ROLLOUT_EPISODES", np.nan))
MAX_STEPS = int(os.getenv("MAX_STEPS", np.nan))
HIDDEN_DIM = int(os.getenv("HIDDEN_DIM", np.nan))
CHECKPOINT_PATH = Path(os.getenv("CHECKPOINT_PATH", "."))
EVAL_INTERVAL = int(os.getenv("EVAL_INTERVAL", np.nan))
EVAL_EPISODES = int(os.getenv("EVAL_EPISODES", np.nan))
EVAL_SEED = int(os.getenv("EVAL_SEED", np.nan))
TEST_EPISODES = int(os.getenv("TEST_EPISODES", np.nan))
TEST_SEED = int(os.getenv("TEST_SEED", np.nan))
REWARD_SMOOTH_ENABLED = (
    os.getenv("REWARD_SMOOTH_ENABLED", "True").strip().lower() == "true"
)


def train(seed: int, device: torch.device) -> dict[str, dict[str, float]]:
    """Train once and save the best evaluated actor."""
    set_seed(seed, device)
    env = get_env()
    eval_seed = EVAL_SEED

    try:
        training = _initialize_training(env, device)
        obs_dim = training["obs_dim"]
        state_dim = training["state_dim"]
        predator_count = training["predator_count"]
        actor = training["actor"]
        critic = training["critic"]
        corrector = training["corrector"]
        world_model = training["world_model"]
        trainer = training["trainer"]
        correction_trainer = training["correction_trainer"]
        world_model_trainer = training["world_model_trainer"]

        best_eval_mean = float("-inf")  # changed mean to -inf to make sure it actually saves
        first_capture_episode = None
        recent_captures = deque(maxlen=100)
        episode_index = 0
        update_index = 0
        next_evaluation_episode = EVAL_INTERVAL
        episode_runner = EpisodeRunner(
            env,
            actor,
            critic,
            corrector,
            world_model,
            device
        )

        while episode_index < NUM_EPISODES:
            episodes_in_update = min(
                ROLLOUT_EPISODES,
                NUM_EPISODES - episode_index,
            )
            rollout_buffers, episode_index, first_capture_episode = _collect_rollout_batch(
                seed, episode_index, episodes_in_update, predator_count, obs_dim,
                state_dim, device, episode_runner, recent_captures,
                first_capture_episode,
            )
            _update_trainers(
                rollout_buffers, world_model_trainer, correction_trainer, trainer
            )
            update_index += 1
            should_evaluate = (
                    episode_index >= next_evaluation_episode
                    or episode_index == NUM_EPISODES
            )
            if should_evaluate:
                while next_evaluation_episode <= episode_index:
                    next_evaluation_episode += EVAL_INTERVAL

                evaluation = evaluate_actor(
                    actor, corrector, world_model, device, eval_seed, EVAL_EPISODES
                )
                eval_returns = evaluation["full_observation"]["returns"]
                eval_mean = evaluation["full_observation"]["mean"]
                eval_std = evaluation["full_observation"]["std"]
                eval_capture_rate = evaluation["full_observation"]["capture_rate"]
                for condition, metrics in evaluation.items():
                    print(
                        f"Seed {seed} | Update {update_index} | Episode {episode_index} | "
                        f"{condition}: return {metrics['mean']:.2f} +/- {metrics['std']:.2f} | "
                        f"Capture rate: {metrics['capture_rate']:.0%}"
                    )

                if eval_mean > best_eval_mean:
                    best_eval_mean = eval_mean
                    Utils.save_checkpoint(
                        CHECKPOINT_PATH,
                        {
                            "actor_state_dict": actor.state_dict(),
                            "corrector_state_dict": corrector.state_dict(),
                            "corrector_use_trust": corrector.use_trust,
                            "trust_mode": "target_velocity_consensus",
                            "world_model_state_dict": world_model.state_dict(),
                            "best_eval_mean": best_eval_mean,
                            "best_eval_std": eval_std,
                            "evaluation_returns": eval_returns,
                            "eval_capture_rate": eval_capture_rate,
                            "training_seed": seed,
                            "episode": episode_index,
                            "update": update_index,
                            "config": {
                                "num_episodes": NUM_EPISODES,
                                "rollout_episodes": ROLLOUT_EPISODES,
                                "max_steps": MAX_STEPS,
                                "hidden_dim": HIDDEN_DIM,
                                "ppo_epochs": trainer.ppo_epochs,
                                "clip_param": trainer.clip_param,
                                "entropy_coef": trainer.entropy_coef,
                                "gamma": 0.99,
                                "gae_lambda": 0.95,
                                "learning_rate": 5e-4,
                                "eval_seed": eval_seed,
                                "eval_episodes": EVAL_EPISODES,
                                "eval_policy": "deterministic_argmax",
                                "test_seed": TEST_SEED,
                                "test_episodes": TEST_EPISODES,
                                "recurrent_chunk_length": trainer.recurrent_chunk_length,
                                "world_model_learning_epochs": world_model_trainer.learning_epochs,
                            },
                        },
                    )
                    print(f"Saved best evaluated actor to {CHECKPOINT_PATH}")

        best_checkpoint = Utils.load_checkpoint(CHECKPOINT_PATH, device)
        actor.load_state_dict(best_checkpoint["actor_state_dict"])
        if "corrector_state_dict" in best_checkpoint:
            corrector.load_state_dict(best_checkpoint["corrector_state_dict"])
        if "world_model_state_dict" in best_checkpoint:
            world_model.load_state_dict(best_checkpoint["world_model_state_dict"])
        return {
            "test_results": test_checkpoint(actor, corrector, world_model, device),
        }
    finally:
        env.close()


def _initialize_training(env, device: torch.device) -> dict:
    """Create model, optimizer, and trainer objects for one training run."""
    sample_predator_id = "adversary_0"
    obs_dim = env.observation_space(sample_predator_id).shape[0]
    action_dim = env.action_space(sample_predator_id).n
    state_dim = env.state_space.shape[0]
    predator_count = sum("adversary" in agent for agent in env.possible_agents)

    actor = Actor(obs_dim, HIDDEN_DIM, action_dim).to(device)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=5e-4, eps=1e-5)
    critic = Critic(state_dim, HIDDEN_DIM).to(device)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=5e-4, eps=1e-5)
    corrector = CorrectionBlock(
        obs_dim * predator_count,
        HIDDEN_DIM,
        trust_dim=predator_count,
    ).to(device)
    world_model = WorldModel(
        obs_dim, action_dim, HIDDEN_DIM, state_dim,
        deterministic_dim=HIDDEN_DIM, stochastic_dim=HIDDEN_DIM // 2,
    ).to(device)
    corrector_optimizer = torch.optim.Adam(corrector.parameters(), lr=5e-4, eps=1e-5)
    world_model_optimizer = torch.optim.Adam(world_model.parameters(), lr=5e-4, eps=1e-5)
    trainer = MAPPOTrainer(actor, actor_optimizer, critic, critic_optimizer, ppo_epochs=5)
    correction_trainer = CorrectionTrainer(
        corrector, corrector_optimizer, correction_epochs=1
    )
    world_model_trainer = WorldModelTrainer(
        world_model, world_model_optimizer, learning_epochs=2, reward_smooth_enabled=REWARD_SMOOTH_ENABLED
    )
    return {
        "obs_dim": obs_dim,
        "state_dim": state_dim,
        "predator_count": predator_count,
        "actor": actor,
        "critic": critic,
        "corrector": corrector,
        "world_model": world_model,
        "trainer": trainer,
        "correction_trainer": correction_trainer,
        "world_model_trainer": world_model_trainer,
    }


def _collect_rollout_batch(seed, episode_index, episodes_in_update, predator_count,
                           obs_dim, state_dim, device, episode_runner,
                           recent_captures, first_capture_episode):
    """Collect one on-policy batch while keeping the policy fixed."""
    rollout_buffers = []
    batch_captures = 0
    for _ in range(episodes_in_update):
        buffer = RolloutBuffer(
            MAX_STEPS, predator_count, obs_dim, state_dim, HIDDEN_DIM, device
        )
        result = episode_runner.run_episode(seed + episode_index, buffer)
        rollout_buffers.append(buffer)
        episode_index += 1
        recent_captures.append(result["captured"])
        if result["captured"]:
            batch_captures += 1
            if first_capture_episode is None:
                first_capture_episode = episode_index
        print(
            f"Seed {seed} | Episode {episode_index} | "
            f"Steps: {result['steps']} | Train return: {result['rewards']:.2f} | "
            f"Captured: {'yes at step ' + str(result['capture_step']) if result['captured'] else 'no'} | "
            f"Recent capture rate (last {len(recent_captures)}): "
            f"{np.mean(recent_captures):.0%} | "
            f"First capture episode: {first_capture_episode or 'none'}"
        )
    print(
        f"Seed {seed} | Rollout batch capture rate: "
        f"{batch_captures / episodes_in_update:.0%} ({batch_captures}/{episodes_in_update})"
    )
    return rollout_buffers, episode_index, first_capture_episode


def _update_trainers(rollout_buffers, world_model_trainer, correction_trainer, trainer):
    """Update the world model, corrector, then actor and critic on one batch."""
    world_model_trainer.update(rollout_buffers)
    prior_observations = world_model_trainer.reconstruct_observations(rollout_buffers)
    correction_metrics = correction_trainer.update(
        rollout_buffers, prior_observations=prior_observations
    )
    print(f"Correction loss: {correction_metrics['correction_loss']:.4f}")
    trainer.update(rollout_buffers)


def evaluate_actor(actor: Actor,
                   corrector: CorrectionBlock,
                   world_model: WorldModel,
                   device: torch.device,
                   seed: int,
                   episodes: int) -> dict:
    """Evaluate the policy under the supported observation conditions."""
    evaluator = EpisodeEvaluator(actor, corrector, world_model, device)
    results = {}
    for condition, masking, correction in (
            ("full_observation", False, None),
            ("sensor_loss", True, None),
            ("corrected_sensor_loss", True, corrector),
    ):
        episode_results = evaluator.evaluate_policy(
            seed, episodes, action_mode="argmax", masking=masking,
            correction=correction is not None,
        )
        returns = [episode["return"] for episode in episode_results]
        results[condition] = {
            "returns": returns,
            "mean": float(np.mean(returns)),
            "std": float(np.std(returns)),
            "capture_rate": float(np.mean([episode["captured"] for episode in episode_results])),
        }
    return results


def test_checkpoint(actor: Actor, corrector: CorrectionBlock, world_model: WorldModel,
                    device: torch.device) -> dict[str, float]:
    """Compare a trained actor and random policy on identical held-out seeds."""
    print(
        f"Testing on {TEST_EPISODES} held-out episodes "
        f"(seeds {TEST_SEED}–{TEST_SEED + TEST_EPISODES - 1})..."
    )
    results = {}
    evaluator = EpisodeEvaluator(actor, corrector, world_model, device)
    test_conditions = [
        ("PPO deterministic", "argmax", False, False),
        ("PPO sampled", "sample", False, False),
        ("PPO deterministic obs loss", "argmax", True, False),
        ("PPO sampled obs loss", "sample", True, False),
    ]
    test_conditions.extend([
        ("PPO deterministic corrected obs loss", "argmax", True, True),
        ("PPO sampled corrected obs loss", "sample", True, True),
    ])
    test_conditions.append(("Random", "random", False, False))

    for label, mode, mask, correction in test_conditions:
        episodes = evaluator.evaluate_policy(
            TEST_SEED,
            TEST_EPISODES,
            action_mode=mode,
            masking=mask,
            correction=correction,
        )
        returns = [episode["return"] for episode in episodes]
        mean = float(np.mean(returns))
        std = float(np.std(returns))
        capture_rate = float(np.mean([episode["captured"] for episode in episodes]))
        capture_steps = [episode["capture_step"] for episode in episodes if episode["captured"]]
        mean_capture_step = float(np.mean(capture_steps)) if capture_steps else float("nan")
        results[label] = mean
        print(
            f"{label}: return {mean:.2f} +/- {std:.2f} | "
            f"captures {capture_rate:.0%} | "
            f"mean capture step {mean_capture_step:.1f}"
        )
    return results


def test_saved_checkpoint(device: torch.device) -> dict[str, float]:
    """Load the saved actor and test it without running training."""
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"No checkpoint at {CHECKPOINT_PATH}. Train first or set CHECKPOINT_PATH."
        )

    checkpoint = Utils.load_checkpoint(CHECKPOINT_PATH, device)
    env = get_env()
    try:
        sample_predator_id = "adversary_0"
        observation_dim = env.observation_space(sample_predator_id).shape[0]
        action_dim = env.action_space(sample_predator_id).n
        actor = Actor(observation_dim, HIDDEN_DIM, action_dim).to(device)
        predator_count = sum("adversary" in agent for agent in env.possible_agents)
        trust_dim = (
            predator_count
            if checkpoint.get("corrector_use_trust", False)
            else None
        )
        corrector = CorrectionBlock(
            observation_dim * predator_count,
            HIDDEN_DIM,
            trust_dim=trust_dim,
        ).to(device)
        world_model = WorldModel(
            observation_dim, action_dim, HIDDEN_DIM, env.state_space.shape[0],
            deterministic_dim=HIDDEN_DIM, stochastic_dim=HIDDEN_DIM // 2,
        ).to(device)
    finally:
        env.close()

    actor.load_state_dict(checkpoint["actor_state_dict"])
    if "corrector_state_dict" not in checkpoint:
        raise KeyError(
            f"Checkpoint at {CHECKPOINT_PATH} does not contain corrector weights. "
            "Train again to create a checkpoint compatible with corrected sensor-loss testing."
        )
    corrector.load_state_dict(checkpoint["corrector_state_dict"])
    if "world_model_state_dict" not in checkpoint:
        raise KeyError(
            f"Checkpoint at {CHECKPOINT_PATH} does not contain world-model weights. "
            "Train again to create a checkpoint compatible with model-based correction."
        )
    world_model.load_state_dict(checkpoint["world_model_state_dict"])
    print(f"Loaded checkpoint from {CHECKPOINT_PATH}")
    return test_checkpoint(actor, corrector, world_model, device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or test the MAPPO policy.")
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Test checkpoints/best_actor.pt without running training.",
    )
    args = parser.parse_args()

    device = Utils.get_torch_device()
    print(f"PyTorch device: {device}")
    if args.test_only:
        test_saved_checkpoint(device)
        return

    print(f"Running {NUM_EPISODES} MAPPO episodes with seed {GLOBAL_SEED}...")
    train(GLOBAL_SEED, device)


if __name__ == "__main__":
    main()
