# Knowing When to Stop Thinking — EFE as a Test-Time Compute Controller

> **Paper:** *Knowing When to Stop Thinking: A Dissection of Expected Free Energy as a Test-Time Compute Controller for Latent World-Model Planning* ([arXiv](https://arxiv.org/abs/2610.28011) | [Project Page](https://efereasoning.stonezhang.com/))

Iterative planners on frozen latent world models spend the same refinement
budget on every decision, regardless of how much each additional iteration
actually improves the plan. We treat expected free energy (EFE) as a test-time
compute controller: a stall rule on the planner's (EFE) cost trace halts
refinement per decision, and the epistemic term signals when further thinking
is no longer informative. Across three frozen world-model families and their
native planners, adaptive halting matches the task performance of the best
fixed refinement depth while using a fraction of its iterations, and extending
fixed depth beyond the plateau yields no further gains.

## Repository layout

- `lewm/` — first family: LeWM (JEPA-style latent world model), based on
  [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) (MIT), adapted to
  [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) git
  main. Our additions:
  - `lewm/efe.py` — `EFECostEvaluator`: cost = pragmatic (GoalMSE on the mean
    of K MC-dropout rollouts) − β · epistemic (K-rollout latent disagreement);
    exposes `last_pragmatic` / `last_epistemic` for halting.
  - `lewm/adaptive_solver.py` — `AdaptiveCEMSolver`: ΔEFE early stopping of
    the CEM refinement loop (EMA-smoothed; `halt_signal=cost|efe`); per-env
    depth when `batch_size=1`; sanity: `patience>=n_steps` ≡ fixed CEM
    bit-for-bit.
  - `lewm/config/eval/evaluator/{goalmse,efe}.yaml`,
    `lewm/config/eval/solver/cem_adaptive.yaml`
- `dinowm/` — second family: adaptive-depth CEM for
  [DINO-WM](https://github.com/gaoyuezhou/dino_wm) (`cem_halt.py` planner
  override, `run_battery.sh` runner, `NOTES.md` protocol notes).
- `tdmpc2/` — third family: instrumented MPPI planner for
  [TD-MPC2](https://github.com/nicklashansen/tdmpc2)
  (`plan_instrumented.py` with a bitwise degeneracy guarantee w.r.t. upstream
  `_plan`, `eval_battery.py` JSONL driver, `setup_venv.sh`,
  `download_ckpts.sh`).
- `scene/` — OGBench-Scene environment for LeWM (`download_scene.sh`,
  train/eval configs).
- `scripts/` — experiment orchestration: queue workers, training-ladder
  workers, grids, checkpoint remapping, results collection
  (`scoreboard.py`, `plots.py`), quality probe.
- `requirements/` — pinned dependency stacks per family.
- `results/` — aggregated results table (`results.csv`) and figures.

All scripts are machine-agnostic templates driven by environment variables
(defaults in parentheses):

| Variable | Meaning |
|---|---|
| `LEWM_HOME` (`$HOME/le-wm`) | le-wm checkout with the `lewm/` files overlaid |
| `EXP_HOME` (`$HOME/exp`) | scratch dir: `logs/`, `status.log`, queue files |
| `STABLEWM_HOME` (`$HOME/.stable_worldmodel`) | stable-worldmodel cache (datasets/, checkpoints/) |
| `DINOWM_HOME` / `REPO` (`$HOME/dino_wm`) | upstream DINO-WM checkout |
| `TDMPC2_REPO` (`$HOME/tdmpc2`), `TDMPC2_ROOT` (`$HOME/tdmpc2/tdmpc2`) | upstream TD-MPC2 checkout / inner package dir |
| `TDMPC2_VENV` (`$HOME/tdmpc2_venv`), `CKPT_BASE`, `DATASET_DIR` | family-specific venv / checkpoint / data roots |

## Installation

Each family runs in its own [uv](https://github.com/astral-sh/uv) venv with a
pinned stack (CUDA 12.4 wheels; a 4×GPU box reproduces every battery below).

**LeWM** (`requirements/lewm_freeze.txt`):

```bash
git clone https://github.com/lucas-maes/le-wm $LEWM_HOME
cp -r lewm/* $LEWM_HOME/               # overlay our evaluator/solver/configs
cd $LEWM_HOME && uv venv .venv && source .venv/bin/activate
uv pip install -r <repo>/requirements/lewm_freeze.txt
uv pip install "git+https://github.com/galilai-group/stable-worldmodel"  # git main
```

**DINO-WM** (`requirements/dwm_freeze.txt`):

```bash
git clone https://github.com/gaoyuezhou/dino_wm $HOME/dino_wm
uv venv $HOME/venvs/dwm && uv pip install --python $HOME/venvs/dwm/bin/python \
  -r requirements/dwm_freeze.txt
cp dinowm/cem_halt.py dinowm/cem_halt.yaml dinowm/run_battery.sh $HOME/dino_wm/
```

**TD-MPC2** (`requirements/tdmpc2_pins.txt`; or just run the installer):

```bash
git clone https://github.com/nicklashansen/tdmpc2 $HOME/tdmpc2
./tdmpc2/setup_venv.sh $HOME/tdmpc2_venv   # uv venv + pins + smoke test
./tdmpc2/download_ckpts.sh $HOME/tdmpc2_ckpts
```

## Datasets and checkpoints

- **LeWM**: datasets and pretrained world models from the `quentinll/lewm-*`
  HuggingFace collection
  ([checkpoints & data](https://huggingface.co/collections/quentinll/lewm));
  HDF5 datasets go under `$STABLEWM_HOME/datasets/`. OGBench-Scene:
  `scene/download_scene.sh` (downloads the LANCE table from HF and converts to
  HDF5). Ladder checkpoints are retrained locally via
  `scripts/launch_train.sh`.
- **DINO-WM**: the authors' checkpoints (`pusht`, `wall`, `point_maze`) from
  the OSF project referenced in `dinowm/NOTES.md` (`checkpoints/outputs.zip`);
  unzip under `$CKPT_BASE` so that `$CKPT_BASE/outputs/<model_name>/` holds
  `hydra.yaml` + `checkpoints/model_latest.pth`.
- **TD-MPC2**: 20 single-task 5M DMControl checkpoints from HF
  [`nicklashansen/tdmpc2`](https://huggingface.co/nicklashansen/tdmpc2) via
  `tdmpc2/download_ckpts.sh` (loaded with `model_size=5`).

## Reproducing the experiments

All long-running batteries follow the same queue pattern: a text queue file
(one run per line, `NAME|...` fields), one worker per GPU, idempotent restarts
(a run is skipped if its log already contains the result marker), and progress
markers appended to `$EXP_HOME/status.log`.

**LeWM batteries** (`scripts/worker.sh <GPU> <queuefile> [waitmarker]`, lines
`NAME|CONFIG|POLICY|EXTRA_HYDRA_OVERRIDES`):

```bash
echo "tworoom_adaEFE|tworoom|tworooms/lewm|evaluator=efe evaluator.beta=0 solver=cem_adaptive solver.halt_signal=efe" > q_gpu0
scripts/worker.sh 0 q_gpu0
```

Convenience suites: `scripts/run_efe_suite.sh` (β dose–response),
`scripts/run_mvp1_suite.sh` (fixed-depth curve + adaptive halting),
`scripts/grid_env.sh <GPU> <config> <policy>` (full per-env grid),
`scripts/v2_sanity.sh` (degeneracy sanity: `patience=999` ≡ fixed depth).

**Model-quality ladders** (`scripts/launch_train.sh` +
`scripts/ladder_worker.sh <GPU> <RUN> <EVALCFG>`): trains a world model,
then, as per-epoch checkpoints appear, runs the held-out prediction-error
probe (`scripts/quality_probe.py`) and the β evals on each ladder epoch —
the model-quality dose–response.

**DINO-WM battery** (`dinowm/run_battery.sh` staged into the upstream repo;
queued via `scripts/dino_worker.sh <queuefile>`):

```bash
./run_battery.sh pusht fixed 30        # fixed-depth / overthinking point
./run_battery.sh pusht halt 1e-2       # adaCost halting
./run_battery.sh pusht efe 0.1 4       # EFE arm (beta, K rollouts)
```

**TD-MPC2 battery** (`tdmpc2/eval_battery.py`; queued via
`scripts/td_worker.sh <GPU> <queuefile>`): per-task degeneracy gate
(`--verify-degeneracy`), fixed-iteration sweep (`--iterations k`), halting arm
(`--halt-eps 1e-2`), EFE arm (`--beta`); one JSON line per run.

**Aggregation**: `scripts/scoreboard.py` / `scripts/collect.sh` for live
scoreboards, `scripts/plots.py` to regenerate `results/results.csv` and the
figure suite from `$EXP_HOME/logs`.

## License

This repository's own code is released under the MIT License (see
`LICENSE`). It builds on and interoperates with upstream projects, whose
licenses are respected and retained: le-wm (MIT, kept at `lewm/LICENSE`),
stable-worldmodel / stable-pretraining, DINO-WM (MIT), and TD-MPC2 (MIT);
the `dinowm/` and `tdmpc2/` overlays contain derived planner code as noted in
their file headers and `NOTES.md`. Datasets and pretrained checkpoints are
distributed by their original authors under their respective terms.
