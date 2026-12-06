# Trust-weighted RMIO experiments

Two experiment folders, identical code and scripts, differing only in `config.env` → `TRUST_MODE`:

| Folder | `TRUST_MODE` | Method / run prefix | Label in tables and charts | Source branch |
|---|---|---|---|---|
| `trustconsensus-experiment/` | `consensus` | `rmio-consensus` | RMIO + reward smoothing + consensus | `feature/trustconsensus` (`1b25306`) |
| `trustv2-experiment/` | `oracle` | `rmio-oracle` | RMIO + reward smoothing + oracle | `feature/trustv2` (`80aa0f3`) |

Base: the RMIO experiment code in `develop/` (`feature/rmio-sweep` working tree, see `RMIO_PORT.md`),
copied as is. `develop/` itself is not modified and its RMIO results stay tied to its code. Nothing
is committed; these folders are plain copies.

## Protocol

Identical to the plain-RMIO run (`RMIO_PORT.md`): 50 seeds, masked-training blackouts, same budget
and extension rule, validation (with the correction block and trust active), checkpoint selection,
21-condition × 300-episode sweep with paired blackouts, same analysis. Correction block training
is unchanged (one full-batch gradient step per update), as for plain RMIO.

## What trust does

Each pursuer gets a trust score, trust = 1 / (1 + error). Its world-model prediction is multiplied
by that score before entering the correction block (`CorrectionBlock`, copied unchanged from the
trust branches; trust adds no network weights). Only blind pursuers' predictions are used, so in
practice only their trust matters.

| | Oracle (`trustv2`) | Consensus (`trustconsensus`) |
|---|---|---|
| error | mean squared difference between the prediction and the **true observation** (16 values) | squared deviation of the pursuer's **prey-velocity** estimate (last 2 values) from the team average |
| inputs at execution | true observation of blind pursuers | sighted: real observation; blind: prediction only |
| deployable | **no, as implemented** (reads simulator ground truth); upper bound only | yes |

Where it is computed:
- training targets: `CorrectionTrainer._trust` (true observations are the supervision targets here,
  so using them is fine in both modes)
- training episodes, validation and test: `RmioObserver.trust`, before the sighted pursuers'
  predictions are zeroed (same order as the trust branches' `EpisodeRunner` / `EpisodeEvaluator`)

Caveats to report:
- **Oracle** reads ground truth for blind pursuers. In MPE a blind pursuer's observation could in
  principle be rebuilt exactly from one sighted teammate's observation plus its own velocity; but if
  that were done, the world model and correction block would not be needed at all. Treat oracle as
  an upper bound for trust weighting, not as a method.
- **Consensus** checks only the prey's velocity, not its position. The team average includes the
  pursuer's own estimate. With 2 of 3 blind, the "consensus" is two predictions plus one real value.

## Changes relative to `develop/`

| File | Change |
|---|---|
| `config.env`, `utils/Config.py` | `TRUST_MODE` (none / oracle / consensus), validated |
| `policies/CorrectionBlock.py` | from `feature/trustconsensus` (same in both trust branches): optional `trust_dim`, `trust_score` argument |
| `policies/trainers/CorrectionTrainer.py` | `trust_mode` parameter; `_trust()` with the oracle (trustv2) and consensus (trustconsensus) formulas |
| `utils/RmioObserver.py` | `trust()` per step; passes it to the correction block; keeps `last_trust` for diagnostics |
| `main.py` | variant label `rmio-<mode>`; `trust_dim` in `build_models`; `trust_mode` to the trainer; sweep reads `trust_mode` from the checkpoint (default none) |
| `scripts/run_rmio_seeds.sh` | run prefix from `TRUST_MODE`; joint analysis with every sibling experiment that has results; `PYTHON` interpreter; job count on Windows / macOS / Linux, venv-aware; bash 3.2 safe |
| `scripts/analyze_sweep.py` | labels and colors for the two variants; contrasts Consensus − RMIO, Consensus − Blackout training, Oracle − RMIO, Oracle − Consensus; `--methods` |
| `scripts/diag_corrector.py` | correction-block diagnostic (reconstruction error, action changes, corrector on/off, trust statistics) |
| `trust.py`, `TRUST.cmd`, `scripts/procs.py`, `scripts/progress.py`, `scripts/run_trust_sequence.sh` | menu, background launcher (Windows / macOS / Linux), progress view, sequencer |
| `utils/Utils.py` | `CUDA_VISIBLE_DEVICES=-1` forces CPU (also over Apple MPS) |
| removed | `scripts/launch_rmio_seeds.cmd`, `scripts/keep_fast.ps1` (Task Scheduler route; replaced by `trust.py`) |

## Running

**Windows:** double-click `TRUST.cmd` in the experiment folder. **macOS / Linux:** `python3 trust.py`.
Each folder's menu starts its own experiment (option 1: consensus in `trustconsensus-experiment`,
oracle in `trustv2-experiment`); both menus also offer: start both in sequence (consensus, then
oracle), progress of both experiments (snapshot or live), and stop. Without the menu:
`python trust.py start [this|both|consensus|oracle] [--jobs N]`, `python trust.py progress [--watch]`,
`python trust.py stop`. `scripts\progress.cmd` opens the live progress view directly.

What Start does:
- checks that the Python running the menu has the packages the runs need (torch, numpy, gymnasium,
  mpe2, python-dotenv, pandas, scipy, matplotlib) and prints the pip command if not
- refuses if an experiment launcher is already running
- suggests how many runs to do in parallel from the free memory (~0.85 GB per run; default 16), asks
  for confirmation
- starts `scripts/run_rmio_seeds.sh 1 50 N` (or `scripts/run_trust_sequence.sh`) in the background
  with **no window**, using the same Python as the menu (so a venv works). The run keeps going after
  the menu or terminal is closed; it stops at logoff / shutdown (start again: finished seeds and
  sweeps are skipped, unfinished seeds restart).

Requirements: Python 3 with the packages above; bash (Windows: Git for Windows, found
automatically, or set `BASH_EXE`; macOS / Linux: built in). CPU only on every OS
(`CUDA_VISIBLE_DEVICES=-1`, also disables Apple MPS).

Logs: `trust_sequence.log` (both in sequence, in `trustconsensus-experiment`) or
`trust_launcher.log` (single experiment) in the experiment folder; per-run logs in `runs/logs/`.
The joint analysis is written to `runs/analysis/` of each experiment when it finishes; the oracle
run's (in sequence: the last one) includes plain RMIO, consensus, oracle and MAPPO when those
folders exist next to it.

Do not edit the code in these folders while a run is going (later processes load the current code).

## Verification before launch (2026-12-05; test outputs deleted afterwards)

| Check | Result |
|---|---|
| No change for plain RMIO: `develop` seed-1 `best_actor.pt` swept with this code (3 episodes × 21 conditions) | ✅ all 63 rows identical to `develop/runs/sweep/` |
| No leak: change a blind pursuer's true observation | ✅ consensus trust unchanged (execution and training); oracle trust changes (as designed) |
| Smoke train, both modes (64 episodes, 2 validations) | ✅ ~230 s each, checkpoints written, `trust_mode` saved |
| Smoke sweep, both modes (2 episodes per condition) | ✅ CSVs with method `rmio-consensus` / `rmio-oracle` |
| Trust varies (`diag_corrector.py`, smoke checkpoints) | consensus: mean 0.97, std 0.03; oracle: mean 0.63, std 0.13 |
| Joint analysis with 5 methods (+ random) | ✅ tables, contrasts and figures written; labels and colors correct |
| Sequencer start / stop | ✅ starts consensus seed 1 with the right prefix; no leftover processes |

Note: consensus trust stays close to 1 (team prey-velocity estimates agree closely), so it may
change little relative to plain RMIO. Oracle trust varies much more.
