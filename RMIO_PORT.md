# RMIO port of the MAPPO blackout experiment

Branch: `feature/rmio-sweep` (off `develop`). Reference experiment: `Neu Proj Folder/coop_pursuit_experiment`
(MAPPO, 50 seeds × {clean, masked}, best-checkpoint sweep, `scripts/analyze_sweep.py`).

Goal: train and sweep RMIO with the same protocol as the MAPPO experiment, so RMIO can be added as
a third method (`rmio`) to the existing tables and figures. The RMIO models (world model, corrector,
actor, critic) and their trainers are unchanged apart from the small edits listed below.

---

## 1. Config comparison (final)

| Setting | MAPPO experiment | RMIO (this branch) | RMIO before the port (`develop`) | Same as MAPPO? |
|---|---|---|---|---|
| Pursuers / prey | 3 / fleeing, p = 0.5, boundary 0.8, push 2.5 | same | 3 / random prey | ✅ |
| Episode length | 100 | 100 | 50 | ✅ |
| Hidden size | 128 | 128 | 128 | ✅ |
| Episodes per update | 32 | 32 | 32 | ✅ |
| Training episodes | 2048, +320 at a time while best no-blackout validation < 75 %, up to 4096 | same | 10,000 | ✅ |
| PPO | 10 epochs, lr 5e-4, clip 0.2, entropy 0.01, recurrent chunk 10, γ 0.99, λ 0.95, Huber δ 10 | same (identical `MAPPOTrainer` code) | 5 epochs | ✅ |
| Training blackouts | masked: 90 % of episodes; start 1–10; length 20–80 or permanent (50 %); 1–2 blinded; zero fill; seeded per episode | same | every episode: 2 of 3 blinded for 10 steps, start anywhere; unseeded (`np.random`) | ✅ |
| Blackout design | own velocity/position (first 4 entries) kept; blind flag to actor; blind mask to critic | same (see §3) | whole observation zeroed; no flag; no mask | ✅ |
| Validation | every 3 updates; 100 episodes (seeds 10000+); no blackout + 2 blinded for 20 steps (start 1–30) | same, corrector on | 100 episodes, no-blackout return only | ✅ |
| Checkpoint choice | best mean of the two validation capture rates (tie: mean return); also `best_noloss`, `final` | same | best no-blackout return | ✅ |
| Training episode seeds | 1,000,000 + seed × 1,000,000 + episode | same | seed + episode (overlapped validation/test seeds and other runs) | ✅ |
| Output | one folder per run: config, learning curve, summary, 3 checkpoints | same, folder `runs/rmio_n3_fleeing-p0.5_s<seed>/` | one `checkpoints/best_actor.pt`, overwritten by every seed | ✅ |
| Sweep | none + {5, 10, 20, 40, permanent} × {1, 2} blinded × {zero, hold} = 21 conditions × 300 seeds (20000+); paired draws; same CSV columns | same; method `rmio` (`rmio_nocorr` with `--no-correction`) | 100 test episodes, 6 fixed conditions, no CSV | ✅ |
| Launcher | CPU only, 2 threads, ≤ 16 jobs machine-wide, restartable | `scripts/run_rmio_seeds.sh`, same behaviour | none | ✅ |
| Distance shaping | team reward − 0.1 × **sum** of the 3 pursuer–prey distances | same (fixed, see §5) | − 0.1 × **mean** of the distances (3× weaker) | ✅ |
| World model / corrector epochs | — | 2 / 1 | 2 / 1 | RMIO only |
| Reward smoothing (world-model reward head) | — | on, σ 0.9, horizon 3 | same | RMIO only |
| Transformer FNN width | — | 4 × embed | same | RMIO only |

---

## 2. Change log

### New files
| File | What |
|---|---|
| `utils/Config.py` | Ported from MAPPO; adds the RMIO-only fields (world-model / correction epochs, reward smoothing, FNN width) so they are recorded in `config.json` and checkpoints. |
| `utils/Blackout.py` | Ported unchanged: `BlackoutSpec`, `BlackoutApplier`, paired test draws, validation blackout, masked-training blackouts. |
| `utils/Prey.py` | Ported unchanged: fleeing prey. |
| `utils/RmioObserver.py` | The RMIO observation step under the MAPPO blackout rules; used by both training and evaluation (§3). |
| `utils/Evaluation.py` | Port of MAPPO's evaluation (same seeding, metrics: capture, capture step, return, distance, spread, angular gap, collisions); the policy is RMIO (actor + world model + corrector). `correction=False` gives the corrector ablation. |
| `scripts/analyze_sweep.py` | Ported; see changes below. |
| `scripts/run_rmio_seeds.sh` | Train seeds FIRST..LAST → sweep each `best_actor.pt` (optionally `NOCORR=1` for the ablation) → joint analysis with the MAPPO runs (`MAPPO_RUNS`, default `../../Neu Proj Folder/coop_pursuit_experiment/runs`). |
| `scripts/launch_rmio_seeds.cmd` | Task Scheduler wrapper (seeds 1–50, 16 jobs). |
| `scripts/keep_fast.ps1` | Ported; also matches the RMIO launchers. |

### Changed files
| File | Change |
|---|---|
| `config.env` | MAPPO values + RMIO-only settings; `MASKED_TRAINING=true`. |
| `main.py` | Rewritten after the MAPPO `main.py`: `train` (per-run folder, validation, selection rule, extension rule, learning curve incl. correction loss) and `sweep` (`--checkpoint`, `--random`, `--no-correction`). Update order unchanged: world model → corrector (on world-model priors) → PPO. Replaces `--test-only`. |
| `utils/EpisodeRunner.py` | Rewritten for fleeing prey, seeded episodes, masked-training blackouts, `RmioObserver`, critic state with blind mask. |
| `utils/EnvUtils.py` | Replaced by the MAPPO version (`training_episode_seed`, `split_agents`, `seed_action_spaces`). |
| `buffers/RolloutBuffer.py` | Optional `actor_obs_dim`, so the actor input can be one wider than the observation (blind flag). |
| `policies/trainers/WorldModelTrainer.py` | One line: state target is `buffer.states[:t, :state_dim]`, i.e. the plain env state without the critic's blind mask. |
| `utils/RewardUtils.py` | Distance shaping changed to MAPPO's: team reward − 0.1 × sum of distances (was − 0.1 × mean). See §5. |
| `policies/Actor.py` | Removed unused imports that crashed when `TEST_OBSERVATION_FAILURE_STEPS` is not set. |
| `.gitignore` | Ignores `runs*/`. |

### Removed files
`utils/ObservationUtils.py` (unseeded fixed blackout; replaced by `utils/Blackout.py`), `utils/EpisodeEvaluator.py` (replaced by `utils/Evaluation.py`).

### `analyze_sweep.py` changes
- `--runs` takes several folders, e.g. `--runs runs "<MAPPO>/runs"`; the random baseline is loaded only once.
- Methods come from the data: any of `clean`, `masked`, `rmio`, `rmio_nocorr` (RMIO green, ablation purple).
- Table 1 / A1 add Welch contrasts when both methods exist: RMIO − Standard, RMIO − Blackout, RMIO − RMIO (no correction).
- Marker offsets and the Fig 4 panel count adapt to the number of methods. With only clean + masked, the output is unchanged (checked: Table 1 reproduces 82.1 ± 2.4 / 78.4 ± 2.6).

---

## 3. How the blackout rules are applied in RMIO (fixes 1–4)

Each step, for a blind pursuer:

1. **World model and corrector** see its observation as fully lost (all zeros, mask 0), exactly as
   they are trained (`WorldModelTrainer`, `CorrectionTrainer`). The world model runs every step,
   with or without a blackout, so its latent state is current when a blackout starts.
2. The world model's dynamics-only prior estimates the lost observation; the corrector fuses it with
   the sighted pursuers' real observations.
3. **Fix 1:** the true own velocity/position (first 4 entries) are put back over the corrected ones.
4. **Fix 2:** the blind flag is appended after correction (actor input = obs_dim + 1; world model and
   corrector stay at obs_dim).
5. **Fix 3:** the critic gets env state + blind mask (mask at the end); the world model's state target
   is the env state alone.
6. **Fix 4:** blackouts come from `utils/Blackout.py`, seeded per episode, with the masked-MAPPO
   training distribution. The corrector's own training still draws random blind sets (RMIO method
   unchanged).

`--no-correction` (method `rmio_nocorr`) gives the actor exactly the masked-MAPPO input instead.

**Consequence:** zero vs. hold fill makes no difference for RMIO (the corrector replaces the fill),
so RMIO's hold rows equal its zero rows. Hold is excluded from the analysis by default.

---

## 4. Verification (smoke test, seed 1, 96 training episodes, 3 test episodes per condition)

| Check | Result |
|---|---|
| Training: validation, checkpoints, learning curve, extension rule | ✅ ran; extension triggered as designed |
| Random-policy sweep vs MAPPO's `random_n3_fleeing-p0.5.csv` | ✅ identical value for value: same env, seeding, prey |
| Blackout start step / blinded pursuers vs MAPPO sweep CSV | ✅ identical on all 63 rows |
| Corrector on vs off | ✅ 40 of 60 blackout episodes differ; 0 of 3 no-blackout episodes |
| Hold vs zero for RMIO | ✅ identical (expected) |
| Joint analysis with all 100 MAPPO runs | ✅ all figures and tables written; MAPPO numbers unchanged |

The smoke-test capture rates themselves mean nothing (barely trained).

**Speed:** one RMIO update (32 episodes) took about 150 s with nothing else running. MAPPO averaged
about 115 s per update with 10–16 runs in parallel. Expect RMIO runs to take noticeably longer than
MAPPO runs; run seeds 1–5 first to measure before launching 50.

---

## 5. Distance-shaping scale (fixed)

- **MAPPO:** every pursuer's reward gets −0.1 × (sum of all 3 pursuer–prey distances), so the team
  reward is env reward − 0.1 × Σd.
- **RMIO before the fix (`utils/RewardUtils.py`):** each pursuer got −0.1 × its own distance, then
  the team mean was taken: env reward − 0.1 × mean(d), i.e. **3× weaker shaping.**
- Why it mattered: PPO normalizes advantages, so the overall reward scale does not matter, but the
  balance between the dense distance penalty (~ −9 per episode for MAPPO vs ~ −3 for RMIO) and the
  +10 capture reward does. Left as it was, a difference between RMIO and MAPPO could have come from
  the reward rather than the world model / corrector. The world model's reward head learns this
  reward too.
- **Fix:** `compute_team_reward` now uses MAPPO's formula. Checked on 60 real environment steps:
  max |MAPPO − RMIO| team reward = 4e-8 (float32 rounding).

---

## 5b. Readiness for the long run

| Check | Result |
|---|---|
| `run_rmio_seeds.sh` run for real (1 seed, stopped after 150 s) | ✅ starts training, writes `runs/logs/train_--seed_1.log`, update 1 completed |
| Memory per training process | ~830 MB peak → 16 parallel ≈ 13–14 GB (machine: 31.7 GB, ~20 GB free) |
| Speed | ~150 s per 32-episode update alone; slower with 16 in parallel. Full-length runs not measured yet |

Recommended order: pilot `bash scripts/run_rmio_seeds.sh 1 5 5`, check time per run and whether runs
reach the 75 % threshold, then `bash scripts/run_rmio_seeds.sh 6 50 16` (finished seeds are skipped).
Run it from Task Scheduler (`scripts\launch_rmio_seeds.cmd`) together with `scripts\keep_fast.ps1`,
like the MAPPO run.

---

## 6. How to run

```bash
# one run / one sweep
python main.py train --seed 1
python main.py sweep --checkpoint runs/rmio_n3_fleeing-p0.5_s1/best_actor.pt [--no-correction]

# all seeds (restartable), then joint analysis into runs/analysis
bash scripts/run_rmio_seeds.sh 1 50 16          # NOCORR=1 to add the corrector ablation
# or from Task Scheduler: scripts\launch_rmio_seeds.cmd

# analysis on its own
python scripts/analyze_sweep.py --runs runs "../../Neu Proj Folder/coop_pursuit_experiment/runs" --out runs/analysis
```
