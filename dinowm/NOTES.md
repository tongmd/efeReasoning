# DINO-WM port of the adaptive-depth (adaCost/dEFE) protocol — integration facts

Staged files (do NOT modify /tmp/dino_wm; these are drop-in copies):

```
cp cem_halt.py   <repo>/planning/cem_halt.py
cp cem_halt.yaml <repo>/conf/planner/cem_halt.yaml
cp run_battery.sh <repo>/run_battery.sh && chmod +x <repo>/run_battery.sh
```

## 1. Where each hook lands (file:line in the dino_wm tree)

| Hook | Location | Fact |
|---|---|---|
| Parent class | `planning/cem.py:8` (`CEMPlanner`) | `CEMHaltPlanner` subclasses it; only `plan()` is overridden. `planning/__init__.py` is empty — hydra resolves `planning.cem_halt.CEMHaltPlanner` by module path, no registration needed. |
| Replaced loop | `planning/cem.py:64-134` (`plan()`) | Our override mirrors it verbatim except: (a) all-success break at `cem.py:131-132` removed (config `success_break` restores it for parity tests), (b) per-traj adaCost halting, (c) K-rollout EFE scoring, (d) per-iteration cost dumps. |
| Sampling call | `planning/cem.py:99-106` | `torch.randn(num_samples, horizon, action_dim).to(device) * sigma[traj] + mu[traj]; action[0]=mu[traj]` — draws from the **global CPU generator**, then moves to GPU. Reproduced byte-for-byte in `cem_halt.py` (see degeneracy notes, §5). |
| Log sink | `planning/base_planner.py:28-39` (`dump_logs`) | Appends one JSON line per call to `logs.json` in the hydra run dir (`log_filename` set at `plan.py:177`). |
| Planner instantiation | `plan.py:178-188` | `hydra.utils.instantiate(cfg_dict["planner"], wm=..., action_dim=..., objective_fn=..., preprocessor=..., evaluator=..., wandb_run=..., log_filename="logs.json")`. Extra yaml keys land in `**kwargs` (parent signature swallows them). |
| Horizon override | `plan.py:190-196` | Non-MPC branch sets `planner.horizon = goal_H` after instantiation — our planner takes this path, so the `horizon:` field in the yaml is cosmetic. |
| action_dim | `plan.py:137` | `dset.action_dim * frameskip` (frameskip comes from the trained model's `hydra.yaml`, default 5 per `conf/train.yaml:45`). |
| WM rollout | `models/visual_world_model.py:284-314` (`rollout`) | Autoregressive; returns `(z_obses, z)`; `separate_emb` (`:172-187`) strips proprio/action dims, so `z_obses["visual"][:, -1]` is the clean final-step visual latent used for the epistemic term. |
| MC-dropout targets | `models/vit.py` | `nn.Dropout` in `FeedForward` (lines 30, 32), `Attention` (line 50 attn-drop; line 56 in `to_out`), and `ViTPredictor.dropout` emb-dropout (line 111). `conf/predictor/vit.yaml`: `dropout: 0.1`, `emb_dropout: 0` — predictor was **trained with p=0.1 dropout**, so MC dropout is well-defined. Toggle: `for m in wm.predictor.modules(): isinstance(m, nn.Dropout) -> m.train(flag)`, flipped on only around the K-rollout scoring block and off before any evaluator call. |
| Checkpoint train/eval mode | `train.py:372-380` + `train.py:538` | Checkpoints are pickled **whole modules** saved after `self.val()`, and `val()` calls `self.model.eval()` — so loaded predictors arrive in eval mode. `plan.py` never calls `.eval()` (verified: no `.eval()` in plan.py/planners/evaluator), so vanilla `CEMPlanner` is deterministic only because of this save-after-val accident. `CEMHaltPlanner.plan()` calls `self.wm.eval()` once, defensively — a no-op for the released checkpoints, consumes no RNG, so parity is unaffected. |
| Config selection | `conf/plan.yaml:3` (`- planner: gd` in defaults) | `planner=cem_halt` works as a group override **only on the base `plan.yaml`**. The per-env `plan_pusht.yaml` / `plan_wall.yaml` / `plan_point_maze.yaml` define an *inline* MPC planner node (no defaults-group entry): `planner=cem_halt` errors there, and `+planner=cem_halt` would merge over the MPC node leaving stray `sub_planner/max_iter` keys. `run_battery.sh` therefore uses `--config-name plan.yaml` and re-applies the per-env settings explicitly (`goal_source`, `objective.alpha`). |
| Per-env plan settings replicated | `conf/plan_pusht.yaml:31` (goal_source dset, alpha 1), `conf/plan_wall.yaml:31` (random_state, alpha 1), `conf/plan_point_maze.yaml:31,39` (random_state, **alpha 0**) | Baked into `run_battery.sh`'s ENV switch. `goal_H` left at the config default (5) unless `GOAL_H` is set. |
| Env vectorization | `plan.py:477-496` | `wall` -> in-process `SerialVectorEnv`; `pusht`/`point_maze` -> `SubprocVectorEnv` with `n_evals` subprocesses (50 workers at protocol default — fine, but the box needs the headless env vars the runner exports). |
| Final eval | `plan.py:325-350` (`perform_planning`) | Calls `planner.plan(...)` once, then `evaluator.eval_actions(actions, action_len, save_video=True, filename="output_final")`, appends `final_eval/*` to `logs.json`. Our `action_len = np.inf` (all actions valid), like the parent. |

## 2. What `logs.json` contains per run (JSON lines, in order)

1. Per-iteration cost entries from `CEMHaltPlanner` (every `log_every` iters, plus final iter and any iter where a trajectory halts):
   `{"step": t, "plan_0/best_elite_cost": [n_evals], "plan_0/mean_elite_cost": [n_evals], "plan_0/pragmatic_elite_mean": [...], "plan_0/epistemic_elite_mean": [...], "plan_0/epistemic_all_mean": [...], "plan_0/active": [bool x n_evals]}`
   — `null` entries for frozen trajectories; pragmatic/epistemic are `null` when K=1. `epistemic_*` = the drift diagnostic.
2. Per-`eval_every` env-eval entries (from `evaluator.eval_actions`, prefix `plan_0/`):
   `{"plan_0/success_rate", "plan_0/mean_state_dist", "plan_0/mean_visual_dist", "plan_0/mean_proprio_dist", "plan_0/mean_div_visual_emb", "plan_0/mean_div_proprio_emb", "step"}`
   — with `eval_every=1` and no success break, this IS the success-vs-depth (overthinking) curve from a single fixed-depth run.
3. One summary entry: halt mode -> `{"plan_0/halt_iters": [n_evals], "plan_0/mean_halt_iter", "plan_0/iters_run"}` (never-halted trajs recorded at the budget); fixed mode -> `{"plan_0/iters_run"}`.
4. One final entry from `perform_planning`: `{"final_eval/success_rate", "final_eval/mean_state_dist", ...}`.

The run dir also gets `plan_targets.pkl` (`plan.py:309-323`) for exact goal-set reuse via `goal_source=file goal_file_path=...`.

## 3. How success is measured per env (`planning/evaluator.py:86-186`)

`eval_actions` rolls the planned actions **open-loop in the real env** (`evaluator.py:112-121`: denormalize, un-frameskip, `env.rollout`), takes the final env state, and calls `env.eval_state(state_g, e_final_state)` (`evaluator.py:158`):

- **pusht** — `env/pusht/pusht_wrapper.py:57-71`: success iff `||goal[:4]-cur[:4]|| < 20` (agent xy + block xy, pixels) AND block-angle diff `< pi/9`. Also returns `state_dist`.
- **wall** — `env/wall/wall_env_wrapper.py:60-66`: success iff `||goal[:2]-cur[:2]|| < 4.5` (dot position).
- **point_maze** — `env/pointmaze/point_maze_wrapper.py:49-55`: success iff `||goal[:2]-cur[:2]|| < 0.5`.

`success_rate` in logs = mean over `n_evals` trajectories; distances (`mean_state_dist` etc.) come along for continuous curves. Seeds: `plan.py:132` gives traj i the seed `seed*i + 1`.

## 4. Wall / point_maze checkpoint acquisition

Layout `plan.py:441-458` expects: `${ckpt_base_path}/outputs/${model_name}/hydra.yaml` + `${ckpt_base_path}/outputs/${model_name}/checkpoints/model_${model_epoch}.pth` (default epoch `latest`). Model names per README: `pusht`, `wall`, `point_maze`. Place the pusht one at `$CKPT_BASE/outputs/pusht`.

**Option A — OSF (preferred, drop-in):** project `bmw48` (view-only key `a56a296ce3b24cceaf408383a175ce28`), file `checkpoints/outputs.zip`, **0.95 GB**, direct download `https://osf.io/download/xvzs4/?view_only=a56a296ce3b24cceaf408383a175ce28`. These are the authors' own checkpoints in the repo's native format (pickled-module dict with keys `encoder/predictor/decoder/action_encoder/proprio_encoder` + `epoch`, plus the training `hydra.yaml`). Conversion: unzip under `$CKPT_BASE`; if the zip root is already `outputs/`, done; if it unpacks as bare `pusht/ wall/ point_maze/`, `mkdir -p $CKPT_BASE/outputs && mv <dirs> $CKPT_BASE/outputs/`. Verify per model: `hydra.yaml` present, `checkpoints/model_latest.pth` present (if only numbered epochs, run with `MODEL_EPOCH=<N>`). The `hydra.yaml` dataset paths resolve through `$DATASET_DIR` (runner exports it).

**Option B — HuggingFace `facebook/jepa-wms`:** files `dino_wm_pusht.pth.tar` (275 MB), `dino_wm_pointmaze.pth.tar` (275 MB), `dino_wm_wall.pth.tar` (269 MB) (plus `jepa_wm_*` and encoder tarballs; repo total 26.7 GB — grab single files only). Caveats: these are **retrainings by the JEPA-WM evaluation paper (arXiv 2512.24497) in their own harness** — single `.pth.tar` bundles, naming `pointmaze` (no underscore), and **no `hydra.yaml`**, so they are NOT drop-in for this repo's `plan.py` (which needs the pickled-module key layout + the training config). Using them requires an adapter: inspect the tar's state-dict keys, rebuild `VWorldModel` submodules, and hand-write a matching `hydra.yaml` — plus results would no longer be the original DINO-WM weights. Use only if OSF is unreachable from the box; note the provenance change in the paper if so.

Point_maze additionally needs mujoco210 + mujoco-py installed (repo README setup); runner exports `MUJOCO_GL=egl`, `SDL_VIDEODRIVER=dummy` for headless.

## 5. Degeneracy / parity notes (paper sanity requirement)

- **Bit-identity recipe:** `planner=cem_halt planner.halt=false planner.K=1 planner.beta=0 planner.success_break=true planner.opt_steps=30` must produce mu/sigma bit-identical to `planner=cem` given the same process-level seed (`plan.py` seeds globals at `plan.py:446`). Holds because (a) the sampling call is copied verbatim and draws from the global **CPU** generator, (b) the K=1 path performs exactly one `wm.rollout` per traj/iter with the same call signature and returns `objective_fn` output untouched (no mean-of-1 arithmetic), (c) `wm.eval()` and `dump_logs` consume no RNG, (d) `evaluator.eval_actions` consumes no torch RNG (env rollouts are seeded internally; WM/decoder deterministic in eval).
- **CUDA vs CPU RNG separation:** MC dropout draws from the CUDA RNG stream; candidate sampling from the CPU stream. Enabling EFE (K>1) therefore does not perturb the candidate sequence — fixed-vs-EFE runs stay candidate-matched until the first distribution divergence.
- **Halting changes the RNG stream:** frozen trajectories skip their `torch.randn` draw, so all later trajectories in the same iteration see a shifted CPU stream. Halt runs are NOT candidate-paired with fixed runs after the first freeze — compare across seeds, not per-trajectory.
- **Cost definition:** halting tracks the EMA of the **mean elite cost** (`topk` mean of the current iteration's candidates, before the distribution update), matching the reference `AdaptiveCEMSolver` "cost" branch (`topk_vals.mean()`); in EFE mode the tracked cost is the full score `pragmatic - beta*epistemic`.
- **Latent evaluator caveat:** the parent's per-iteration `eval_every` env-eval is kept (it is what gives per-depth success), but note it rolls actions in the real env every iteration — wall is in-process and fast; pusht/point_maze pay a subprocess env rollout per iteration. Set `planner.eval_every` larger if that dominates runtime (cost curves in §2.1 are still logged every iteration).
- `torch.argsort` (parent used it; kept) is deterministic for identical input bits; K=1 path feeds identical bits, so elite selection matches even on ties.
