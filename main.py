"""RMIO pursuit experiments, using the protocol of the MAPPO blackout experiment.

  python main.py train [--pursuers N] [--prey random|fleeing] [--seed S]
      Train RMIO (actor/critic + world model + corrector) under the masked-training blackouts.
      TRUST_MODE in config.env selects plain RMIO, oracle trust or consensus trust.
      Writes runs/<run>/ with best_actor.pt, best_noloss_actor.pt, final_actor.pt,
      learning_curve.csv, config.json, training_summary.json.

  python main.py sweep --checkpoint runs/<run>/best_actor.pt [...] [--no-correction]
  python main.py sweep --random --pursuers N --prey random|fleeing
      Blackout evaluation sweep. One CSV row per episode in runs/sweep/ (same columns as the
      MAPPO experiment, method = "rmio", or "rmio_nocorr" with --no-correction).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from buffers.RolloutBuffer import RolloutBuffer
from policies.Actor import Actor
from policies.CorrectionBlock import CorrectionBlock
from policies.Critic import Critic
from policies.WorldModel import WorldModel
from policies.trainers.CorrectionTrainer import CorrectionTrainer
from policies.trainers.MAPPOTrainer import MAPPOTrainer
from policies.trainers.WorldModelTrainer import WorldModelTrainer
from utils import Utils
from utils.Blackout import (FILL_METHODS, actor_obs_dim, critic_state_dim, paired_draw,
                            validation_blackout)
from utils.Config import CONFIG
from utils.EnvUtils import get_env, set_seed, training_episode_seed
from utils.EpisodeRunner import EpisodeRunner
from utils.Evaluation import RmioModels, evaluate, run_eval_episode

LEARNING_RATE = 5e-4
PPO_EPOCHS = 10            # same as the MAPPO experiment
SWEEP_LENGTHS = (5, 10, 20, 40, None)  # None = permanent


# --------------------------------------------------------------------------- naming

def prey_label() -> str:
    if CONFIG.prey_type == "fleeing":
        return f"fleeing-p{CONFIG.flee_prob:g}"
    return "random"


def variant_label() -> str:
    label = "rmio" if CONFIG.masked_training else "rmio-clean"
    # hyphen, not underscore: the analysis splits run-folder names on "_"
    return label if CONFIG.trust_mode == "none" else f"{label}-{CONFIG.trust_mode}"


def run_name() -> str:
    return f"{variant_label()}_n{CONFIG.num_pursuers}_{prey_label()}_s{CONFIG.seed}"


# --------------------------------------------------------------------------- models

def env_dims(env) -> dict:
    n = CONFIG.num_pursuers
    obs_dim = int(env.observation_space("adversary_0").shape[0])
    env_state_dim = int(env.state_space.shape[0])
    return {
        "obs_dim": obs_dim,                          # world model / corrector (per pursuer)
        "actor_obs_dim": actor_obs_dim(obs_dim),     # + blind flag
        "action_dim": int(env.action_space("adversary_0").n),
        "env_state_dim": env_state_dim,              # world model state head
        "critic_state_dim": critic_state_dim(env_state_dim, n),  # + blind mask
    }


def build_models(dims: dict, device: torch.device) -> dict:
    n = CONFIG.num_pursuers
    hidden = CONFIG.hidden_dim
    return {
        "actor": Actor(dims["actor_obs_dim"], hidden, dims["action_dim"]).to(device),
        "critic": Critic(dims["critic_state_dim"], hidden).to(device),
        "corrector": CorrectionBlock(dims["obs_dim"] * n, hidden,
                                     trust_dim=None if CONFIG.trust_mode == "none" else n).to(device),
        "world_model": WorldModel(dims["obs_dim"], dims["action_dim"], hidden, dims["env_state_dim"],
                                  deterministic_dim=hidden, stochastic_dim=hidden // 2).to(device),
    }


def adam(module) -> torch.optim.Optimizer:
    return torch.optim.Adam(module.parameters(), lr=LEARNING_RATE, eps=1e-5)


# --------------------------------------------------------------------------- training

def validate(env, models: RmioModels, device: torch.device) -> dict:
    """Validation seeds only: no loss, and the fixed hard blackout (N-1 blinded), corrector on."""
    n = CONFIG.num_pursuers
    no_loss = evaluate(env, models, device, CONFIG.eval_seed, CONFIG.eval_episodes, lambda s: None)
    blackout = evaluate(env, models, device, CONFIG.eval_seed, CONFIG.eval_episodes,
                        lambda s: validation_blackout(s, n))
    return {
        "val_capture_noloss": no_loss["capture_rate"],
        "val_capture_blackout": blackout["capture_rate"],
        "val_return_noloss": no_loss["env_return"],
        "val_return_blackout": blackout["env_return"],
        # Same selection rule as the MAPPO experiment: mean of the two capture rates,
        # ties broken by mean env return.
        "selection_score": (no_loss["capture_rate"] + blackout["capture_rate"]) / 2,
        "selection_tiebreak": (no_loss["env_return"] + blackout["env_return"]) / 2,
    }


def save_checkpoint(path: Path, models: dict, dims: dict, selection: str, progress: dict,
                    validation: dict, trainers: dict) -> None:
    ppo = trainers["ppo"]
    torch.save({
        "actor_state_dict": models["actor"].state_dict(),
        "world_model_state_dict": models["world_model"].state_dict(),
        "corrector_state_dict": models["corrector"].state_dict(),
        **dims,
        "variant": variant_label(),
        "selection": selection,
        "training_seed": CONFIG.seed,
        **progress,
        "validation": validation,
        "config": CONFIG.as_dict(),
        "trainer": {
            "ppo_epochs": ppo.ppo_epochs,
            "clip_param": ppo.clip_param,
            "entropy_coef": ppo.entropy_coef,
            "recurrent_chunk_length": ppo.recurrent_chunk_length,
            "learning_rate": LEARNING_RATE,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "world_model_epochs": trainers["world_model"].learning_epochs,
            "correction_epochs": trainers["correction"].correction_epochs,
        },
    }, path)


def update_trainers(buffers: list[RolloutBuffer], trainers: dict) -> float:
    """World model, then corrector (on world-model priors), then actor and critic."""
    trainers["world_model"].update(buffers)
    priors = trainers["world_model"].reconstruct_observations(buffers)
    correction = trainers["correction"].update(buffers, prior_observations=priors)
    trainers["ppo"].update(buffers)
    return correction["correction_loss"]


def train(device: torch.device) -> Path:
    seed = CONFIG.seed
    set_seed(seed, device)
    run_dir = Path(CONFIG.runs_dir) / run_name()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(CONFIG.as_dict(), indent=2))
    env = get_env(render_mode="human" if CONFIG.render else None)
    eval_env = get_env()

    try:
        n = CONFIG.num_pursuers
        dims = env_dims(env)
        models = build_models(dims, device)
        trainers = {
            "ppo": MAPPOTrainer(models["actor"], adam(models["actor"]),
                                models["critic"], adam(models["critic"]), ppo_epochs=PPO_EPOCHS),
            "world_model": WorldModelTrainer(models["world_model"], adam(models["world_model"]),
                                             learning_epochs=CONFIG.world_model_epochs,
                                             reward_smooth_enabled=CONFIG.reward_smooth_enabled),
            "correction": CorrectionTrainer(models["corrector"], adam(models["corrector"]),
                                            correction_epochs=CONFIG.correction_epochs,
                                            trust_mode=CONFIG.trust_mode),
        }
        policy = RmioModels(models["actor"], models["world_model"], models["corrector"])
        runner = EpisodeRunner(env, models["actor"], models["critic"], models["corrector"],
                               models["world_model"], device)

        best = {"score": (-1.0, float("-inf"))}
        best_noloss = {"score": (-1.0, float("-inf"))}
        recent_captures = deque(maxlen=100)
        episode_index = update_index = env_steps = 0
        start_time = time.perf_counter()

        curve_path = run_dir / "learning_curve.csv"
        curve_fields = ["update", "episode", "env_steps", "wall_time_s", "train_capture_recent100",
                        "val_capture_noloss", "val_capture_blackout", "val_return_noloss",
                        "val_return_blackout", "selection_score", "target_episodes",
                        "correction_loss"]
        target = CONFIG.num_episodes
        cap = max(CONFIG.max_episodes, CONFIG.num_episodes)
        with curve_path.open("w", newline="") as curve_file:
            curve = csv.DictWriter(curve_file, fieldnames=curve_fields)
            curve.writeheader()

            while episode_index < target:
                buffers = []
                batch_size = min(CONFIG.rollout_episodes, target - episode_index)
                batch_captures = 0
                for _ in range(batch_size):
                    buffer = RolloutBuffer(CONFIG.max_steps, n, dims["obs_dim"],
                                           dims["critic_state_dim"], CONFIG.hidden_dim, device,
                                           actor_obs_dim=dims["actor_obs_dim"])
                    result = runner.run_episode(training_episode_seed(seed, episode_index), buffer)
                    buffers.append(buffer)
                    episode_index += 1
                    env_steps += result["steps"]
                    recent_captures.append(result["captured"])
                    batch_captures += result["captured"]

                correction_loss = update_trainers(buffers, trainers)
                update_index += 1
                print(f"[{run_name()}] update {update_index} | episode {episode_index} | "
                      f"steps {env_steps} | batch capture {batch_captures}/{batch_size} | "
                      f"recent100 {np.mean(recent_captures):.0%} | "
                      f"correction loss {correction_loss:.4f}", flush=True)

                at_target = episode_index >= target
                if update_index % CONFIG.eval_interval_updates and not at_target:
                    continue

                validation = validate(eval_env, policy, device)
                progress = {"update": update_index, "episode": episode_index, "env_steps": env_steps}
                curve.writerow({
                    **progress,
                    "wall_time_s": round(time.perf_counter() - start_time, 2),
                    "train_capture_recent100": float(np.mean(recent_captures)),
                    **{k: validation[k] for k in curve_fields if k in validation},
                    "target_episodes": target,
                    "correction_loss": correction_loss,
                })
                curve_file.flush()
                print(f"[{run_name()}] VALIDATION update {update_index} | "
                      f"no-loss capture {validation['val_capture_noloss']:.0%} | "
                      f"blackout capture {validation['val_capture_blackout']:.0%} | "
                      f"score {validation['selection_score']:.3f}", flush=True)

                score = (validation["selection_score"], validation["selection_tiebreak"])
                if score > best["score"]:
                    best = {"score": score}
                    save_checkpoint(run_dir / "best_actor.pt", models, dims, "best", progress,
                                    validation, trainers)
                noloss_score = (validation["val_capture_noloss"], validation["val_return_noloss"])
                if noloss_score > best_noloss["score"]:
                    best_noloss = {"score": noloss_score}
                    save_checkpoint(run_dir / "best_noloss_actor.pt", models, dims, "best_noloss",
                                    progress, validation, trainers)
                if at_target:
                    best_capture = best_noloss["score"][0]
                    if CONFIG.val_threshold > 0 and best_capture < CONFIG.val_threshold and target < cap:
                        target = min(target + CONFIG.extension_episodes, cap)
                        print(f"[{run_name()}] best no-loss validation {best_capture:.0%} < threshold "
                              f"{CONFIG.val_threshold:.0%}: extending to {target} episodes", flush=True)
                        continue
                    save_checkpoint(run_dir / "final_actor.pt", models, dims, "final", progress,
                                    validation, trainers)

        best_capture = best_noloss["score"][0]
        summary = {
            "episodes_used": episode_index,
            "base_episodes": CONFIG.num_episodes,
            "extended": episode_index > CONFIG.num_episodes,
            "best_noloss_validation": best_capture,
            "val_threshold": CONFIG.val_threshold,
            "reached_threshold": CONFIG.val_threshold <= 0 or best_capture >= CONFIG.val_threshold,
            "wall_time_s": round(time.perf_counter() - start_time, 1),
        }
        (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"[{run_name()}] done in {time.perf_counter() - start_time:.0f}s -> {run_dir} | {summary}")
        return run_dir
    finally:
        env.close()
        eval_env.close()


# --------------------------------------------------------------------------- sweep

SWEEP_FIELDS = ["method", "selection", "training_seed", "pursuers", "prey", "blackout_length",
                "num_blinded", "fill", "start_step", "test_seed", "captured", "capture_step",
                "captured_before_blackout", "env_return", "mean_distance", "spread",
                "max_angular_gap", "collisions", "steps"]


def sweep_conditions(n: int):
    yield None, 0, "none"
    for length in SWEEP_LENGTHS:
        for num_blinded in range(1, n):
            for fill in FILL_METHODS:
                yield length, num_blinded, fill


def run_sweep(models: RmioModels | None, labels: dict, out_path: Path, device: torch.device,
              correction: bool = True) -> None:
    n = CONFIG.num_pursuers
    policy = "random" if models is None else "argmax"
    if models is not None:
        models.set_mode(False)
    env = get_env()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seeds = range(CONFIG.test_seed, CONFIG.test_seed + CONFIG.test_episodes)
    draws = {seed: paired_draw(seed, n) for seed in seeds}
    started = time.perf_counter()
    try:
        with out_path.open("w", newline="") as out_file:
            writer = csv.DictWriter(out_file, fieldnames=SWEEP_FIELDS)
            writer.writeheader()
            for length, num_blinded, fill in sweep_conditions(n):
                captures = 0
                for seed in seeds:
                    spec = draws[seed].spec(length, num_blinded, fill) if num_blinded else None
                    result = run_eval_episode(env, models, device, seed, spec, policy, correction)
                    captures += result["captured"]
                    writer.writerow({
                        **labels,
                        "pursuers": n,
                        "prey": prey_label(),
                        "blackout_length": "none" if spec is None else spec.length_label,
                        "num_blinded": num_blinded,
                        "fill": fill,
                        "start_step": "" if spec is None else spec.start,
                        "test_seed": seed,
                        **{k: result[k] for k in SWEEP_FIELDS if k in result},
                    })
                out_file.flush()
                length_label = "none" if not num_blinded else ("permanent" if length is None else length)
                print(f"[{out_path.stem}] length={length_label} "
                      f"blinded={num_blinded} fill={fill}: capture {captures / len(seeds):.0%} "
                      f"({time.perf_counter() - started:.0f}s)", flush=True)
    finally:
        env.close()


def sweep_checkpoint(path: Path, device: torch.device, correction: bool = True) -> None:
    checkpoint = torch.load(path, map_location=device)
    saved = checkpoint["config"]
    # The scenario and blackout design must match training; the test protocol comes from the
    # current CONFIG.
    CONFIG.update(**{k: saved[k] for k in ("num_pursuers", "prey_type", "flee_prob", "flee_boundary",
                                           "flee_push", "max_steps", "hidden_dim", "masked_training",
                                           "seed", "keep_proprioception", "blind_flag",
                                           "critic_blind_mask")})
    # Checkpoints from before the trust port have no trust_mode -> plain RMIO.
    CONFIG.update(trust_mode=saved.get("trust_mode", "none"))
    models = build_models(checkpoint, device)
    models["actor"].load_state_dict(checkpoint["actor_state_dict"])
    models["world_model"].load_state_dict(checkpoint["world_model_state_dict"])
    models["corrector"].load_state_dict(checkpoint["corrector_state_dict"])
    method = checkpoint["variant"] + ("" if correction else "_nocorr")
    labels = {"method": method, "selection": checkpoint["selection"],
              "training_seed": checkpoint["training_seed"]}
    suffix = "" if correction else "_nocorr"
    out = Path(CONFIG.runs_dir) / "sweep" / f"{path.parent.name}__{checkpoint['selection']}{suffix}.csv"
    run_sweep(RmioModels(models["actor"], models["world_model"], models["corrector"]),
              labels, out, device, correction)


def sweep_random(device: torch.device) -> None:
    labels = {"method": "random", "selection": "", "training_seed": ""}
    out = Path(CONFIG.runs_dir) / "sweep" / f"random_n{CONFIG.num_pursuers}_{prey_label()}.csv"
    run_sweep(None, labels, out, device)


# --------------------------------------------------------------------------- CLI

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_scenario(p):
        p.add_argument("--pursuers", type=int, dest="num_pursuers")
        p.add_argument("--prey", choices=["random", "fleeing"], dest="prey_type")
        p.add_argument("--flee-prob", type=float, dest="flee_prob")
        p.add_argument("--episodes", type=int, help="training episodes (train) or test episodes per condition (sweep)")
        p.add_argument("--runs-dir", dest="runs_dir")

    train_parser = sub.add_parser("train", help="RMIO training under the masked-training blackouts")
    add_scenario(train_parser)
    train_parser.add_argument("--seed", type=int)
    train_parser.add_argument("--eval-interval", type=int, dest="eval_interval_updates")
    train_parser.add_argument("--eval-episodes", type=int, dest="eval_episodes")

    sweep_parser = sub.add_parser("sweep", help="blackout evaluation sweep")
    add_scenario(sweep_parser)
    sweep_parser.add_argument("--checkpoint", type=Path, nargs="*", default=[])
    sweep_parser.add_argument("--random", action="store_true", help="random-policy baseline")
    sweep_parser.add_argument("--no-correction", action="store_true",
                              help="ablation: blind pursuers get the plain masked input (method rmio_nocorr)")

    args = vars(parser.parse_args())
    command = args.pop("command")
    episodes = args.pop("episodes")
    checkpoints = args.pop("checkpoint", [])
    random_baseline = args.pop("random", False)
    correction = not args.pop("no_correction", False)
    if episodes is not None:
        args["num_episodes" if command == "train" else "test_episodes"] = episodes
    CONFIG.update(**args)

    device = Utils.get_torch_device()
    print(f"PyTorch device: {device}")
    if command == "train":
        train(device)
        return
    if not checkpoints and not random_baseline:
        parser.error("sweep needs --checkpoint PATH [...] and/or --random")
    for path in checkpoints:
        sweep_checkpoint(path, device, correction)
    if random_baseline:
        sweep_random(device)


if __name__ == "__main__":
    main()
