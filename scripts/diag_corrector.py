"""Correction-block diagnostic on trained checkpoints (permanent blackout of 2 pursuers).

Per checkpoint, on 100 test episodes (seeds 20000-20099):
  - capture rate with the correction block on and off (same policy)
  - how often the corrected input changes a blind pursuer's action (vs the plain masked input)
  - mean-squared error of the blind pursuers' 12 external values: corrector vs zero fill, hold fill,
    and predicting the average; the same for the prey's relative position only
  - trust scores of blind pursuers (mean / std), when TRUST_MODE is not none

Usage (from the experiment folder):  python scripts/diag_corrector.py [seed ...]   (default 1-10)
Writes runs/analysis/corrector_diagnostic.json and prints a summary.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import torch

from main import build_models, run_name
from utils import Utils
from utils.Blackout import PROPRIO_DIMS, BlackoutApplier, paired_draw
from utils.Config import CONFIG
from utils.EnvUtils import get_env, seed_action_spaces, split_agents
from utils.Evaluation import RmioModels, run_eval_episode
from utils.Prey import prey_actions, prey_rng
from utils.RmioObserver import RmioObserver

torch.set_num_threads(1)
DEV = torch.device("cpu")
TEST_SEEDS = range(20000, 20100)
PREY = slice(8, 10)  # prey relative position (obs entries 12-13) after dropping the 4 proprio entries


def spec(s):
    return paired_draw(s, 3).spec(None, 2, "zero")


def diagnose(seed):
    CONFIG.update(seed=seed)
    ck = torch.load(os.path.join(CONFIG.runs_dir, run_name(), "best_actor.pt"), map_location=DEV,
                    weights_only=False)
    saved = ck["config"]
    CONFIG.update(**{k: saved[k] for k in ("num_pursuers", "prey_type", "flee_prob", "flee_boundary",
                                           "flee_push", "max_steps", "hidden_dim", "masked_training",
                                           "keep_proprioception", "blind_flag", "critic_blind_mask")})
    CONFIG.update(trust_mode=saved.get("trust_mode", "none"))
    m = build_models(ck, DEV)
    for k in ("actor", "world_model", "corrector"):
        m[k].load_state_dict(ck[f"{k}_state_dict"])
    models = RmioModels(m["actor"], m["world_model"], m["corrector"])
    models.set_mode(False)
    env = get_env()
    cap_on = np.mean([run_eval_episode(env, models, DEV, s, spec(s), correction=True)["captured"]
                      for s in TEST_SEEDS])
    cap_off = np.mean([run_eval_episode(env, models, DEV, s, spec(s), correction=False)["captured"]
                       for s in TEST_SEEDS])
    truth, corr, hold, trusts, flips, nblind = [], [], [], [], 0, 0
    with torch.no_grad():
        for s in TEST_SEEDS:
            obs, _ = env.reset(seed=s)
            seed_action_spaces(env, s)
            preds, prey = split_agents(env)
            rng = prey_rng(s)
            sp = spec(s)
            app = BlackoutApplier(sp)
            observer = RmioObserver(models.world_model, models.corrector, app, 3, DEV)
            h = Utils.init_hidden_state(3, CONFIG.hidden_dim, device=DEV)
            mask = Utils.init_rnn_mask(3, 1, device=DEV)
            for t in range(CONFIG.max_steps):
                if not env.agents:
                    break
                raw = np.stack([obs[a] for a in preds])
                prev_seen = None if app.last_seen is None else app.last_seen.copy()
                a_obs, true_obs, _ = observer.observe(raw, t)
                base = torch.as_tensor(app.actor_inputs(raw, t), dtype=torch.float32)
                dist, h_new = models.actor(a_obs, h, mask)
                act = dist.probs.argmax(-1)
                if sp.active(t):
                    b = list(sp.blinded)
                    alt, _ = models.actor(base, h, mask)
                    flips += int((alt.probs.argmax(-1)[b] != act[b]).sum())
                    nblind += len(b)
                    truth.append(true_obs[b, PROPRIO_DIMS:16].numpy())
                    corr.append(a_obs[b, PROPRIO_DIMS:16].numpy())
                    hold.append(prev_seen[b, PROPRIO_DIMS:16])
                    if observer.last_trust is not None:
                        trusts.append(observer.last_trust[0, b].numpy())
                observer.record_actions(act)
                h = h_new
                acts = prey_actions(env, prey, rng)
                acts.update({a: int(act[i]) for i, a in enumerate(preds)})
                obs, _, term, trunc, _ = env.step(acts)
                done = all(term.get(a, False) or trunc.get(a, False) for a in preds)
                mask = torch.full((3, 1), 0.0 if done else 1.0)
                if done:
                    break
    env.close()
    T, C, H = map(np.concatenate, (truth, corr, hold))
    mean = np.broadcast_to(T.mean(0), T.shape)

    def mse(a, sl=slice(None)):
        return float(np.mean((a[:, sl] - T[:, sl]) ** 2))

    out = {"seed": seed, "trust_mode": CONFIG.trust_mode, "cap_on": float(cap_on),
           "cap_off": float(cap_off), "flip_rate": flips / nblind,
           "mse_corrector": mse(C), "mse_zero": mse(0 * T), "mse_hold": mse(H), "mse_mean": mse(mean),
           "prey_mse_corrector": mse(C, PREY), "prey_mse_zero": mse(0 * T, PREY),
           "prey_mse_hold": mse(H, PREY), "prey_mse_mean": mse(mean, PREY)}
    if trusts:
        tr = np.concatenate(trusts)
        out.update(trust_mean=float(tr.mean()), trust_std=float(tr.std()))
    return out


def main():
    seeds = [int(s) for s in sys.argv[1:]] or list(range(1, 11))
    results = [diagnose(s) for s in seeds]
    os.makedirs(os.path.join(CONFIG.runs_dir, "analysis"), exist_ok=True)
    path = os.path.join(CONFIG.runs_dir, "analysis", "corrector_diagnostic.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    r = {k: np.array([x[k] for x in results]) for k in results[0] if k not in ("seed", "trust_mode")}
    print(f"{len(results)} checkpoints, trust_mode={results[0]['trust_mode']}")
    print(f"capture on/off: {r['cap_on'].mean():.3f} / {r['cap_off'].mean():.3f}; "
          f"action changed by correction: {r['flip_rate'].mean():.1%}")
    print(f"error reduction vs average: all {np.mean(1 - r['mse_corrector'] / r['mse_mean']):.1%}, "
          f"prey position {np.mean(1 - r['prey_mse_corrector'] / r['prey_mse_mean']):.1%}")
    if "trust_mean" in r:
        print(f"blind-pursuer trust: mean {r['trust_mean'].mean():.3f}, std {r['trust_std'].mean():.3f}")
    print("wrote", path)


if __name__ == "__main__":
    main()
