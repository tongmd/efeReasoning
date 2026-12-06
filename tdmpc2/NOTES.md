# TD-MPC2 third world-model family — integration notes

Upstream: github.com/nicklashansen/tdmpc2 @ commit `8bbc14e` (2025-05-19).
Local clone read at /tmp/tdmpc2. Staged deliverables in /tmp/stage/tdmpc2/.

## Integration point map (file:line, @ 8bbc14e)

| Anchor | Location | What / why |
|---|---|---|
| `TDMPC2._plan` | `tdmpc2/tdmpc2.py:139-207` | The MPPI refinement loop = "thinking depth". Loop body `:174-198`; iteration count `for _ in range(self.cfg.iterations)` at `:174`. |
| candidate sampling | `tdmpc2/tdmpc2.py:177-180` | One `torch.randn` per iteration; pi-prior trajectories sampled ONCE before the loop (`:155-161`). |
| value + elites | `tdmpc2/tdmpc2.py:185-187` | `value = _estimate_value(...).nan_to_num(0)`; `topk(value, num_elites)`. VALUES ARE RETURNS (higher=better) → protocol cost = -value. |
| MPPI update | `tdmpc2/tdmpc2.py:190-195` | Softmax-weighted mean/std, `temperature=0.5`, std clamp [min_std, max_std]. |
| action selection | `tdmpc2/tdmpc2.py:200-207` | Gumbel sample over elite scores (consumes RNG `common/math.py:87-95`), exploration noise only if `not eval_mode` (`:204-205`), warm-start buffer `_prev_mean` write at `:206` (declared `:41`, shift-read at `:167-168`). |
| `TDMPC2._estimate_value` | `tdmpc2/tdmpc2.py:123-137` | H-step latent rollout (reward `:129` via `two_hot_inv`, dynamics `:130`) + terminal bootstrap `:136-137`: `pi(z)` then `Q(..., return_type='avg')`. |
| Q ensemble | `tdmpc2/common/world_model.py:30` | `num_q=5` vectorized heads (`layers.Ensemble`, `common/layers.py:8-33`), `dropout=cfg.dropout=0.01` (train-time only; `model.eval()` set in `tdmpc2.py:33` → dropout inert at plan time). |
| `Q(return_type=...)` | `tdmpc2/common/world_model.py:186-216` | `'all'` returns all 5 head logits, NO RNG; `'avg'`/`'min'` draw `torch.randperm(num_q)[:2]` at `:212` — THE hidden RNG call our traced value replicates. |
| iteration heuristic | `tdmpc2/tdmpc2.py:35` | `cfg.iterations += 2*(action_dim>=20)` — humanoid (a=21) and dog (a=38) silently run 8 iters by default. Our `max_iterations` overrides post-heuristic. |
| compile path | `tdmpc2/tdmpc2.py:46-56` | `plan` property caches `_plan_val`; compiles `_plan` if `cfg.compile`. MUST run `compile=false` (data-dependent halting break). Monkey-patch must reset `_plan_val` (done in `plan_instrumented.instrument`). |
| eval episode loop | `tdmpc2/evaluate.py:71-97` | reset → `agent.act(obs, t0=t==0, ...)` → `env.step`; `info['success']` logged per episode. NOTE `evaluate.py:80` omits `eval_mode` (→ False, stochastic), whereas trainer eval uses `eval_mode=True` (`trainer/online_trainer.py:37`). eval_battery.py defaults to eval_mode=True; `--stochastic-eval` reproduces evaluate.py. |
| cfg plumbing | `tdmpc2/common/parser.py:29-80` | `parse_cfg` needs hydra runtime (`get_original_cwd` at `:57`); eval_battery.py replicates the needed subset + `cfg_to_dataclass` (`:12-26`). `MODEL_SIZE`/`TASK_SET` in `common/__init__.py`. |
| env creation | `tdmpc2/envs/__init__.py:58-83` | `make_env(cfg)` sets `obs_shape/action_dim/episode_length/seed_steps`. |
| DMControl wrapper | `tdmpc2/envs/dmcontrol.py:54-60,110` | action repeat = 2 (two `env.step` per agent action); `Timeout(max_episode_steps=500)` → 500 planner calls/episode, 1000 sim steps. Custom tasks registered `:7-10`. |
| checkpoint load | `tdmpc2/tdmpc2.py:82-96` | accepts `{"model": state_dict}`; `api_model_conversion` handles old formats. Device hardcoded `cuda:0` (`:21`) — GPU mandatory. |

## Staged files

- `plan_instrumented.py` — `InstrumentedTDMPC2` (subclass) + `instrument()`
  (monkey-patch) + `verify_degeneracy()` (bitwise runtime check). Halting =
  adaCost protocol, matching `/tmp/adaptive_solver.py` `halt_signal="cost"`
  branch (`AdaptiveCEMSolver.solve`, EMA at :191-199, stall/halt at :244-267):
  c_t = mean elite cost = -mean(elite score); ema alpha=0.5, ema_0=c_0;
  r_t < eps=1e-2 for p=2 consecutive iters AND t>=n_min=3.
- `eval_battery.py` — JSONL driver (30 eps default), fixed-depth OR halting,
  `--beta` EFE arm, `--verify-degeneracy`.
- `download_ckpts.sh` — HF pull of 20 verified `dmcontrol/<task>-1.pt`.
- `setup_venv.sh` — uv venv `$HOME/tdmpc2_venv`, torch==2.5.1 kept, minimal deps.

## Config knobs (config.yaml, planning block :33-42)

`iterations: 6` (default; effective 8 for humanoid/dog via tdmpc2.py:35),
`num_samples: 512`, `num_elites: 64`, `num_pi_trajs: 24`, `horizon: 3`,
`min_std: 0.05`, `max_std: 2`, `temperature: 0.5`.
Critic/arch: `num_q: 5`, `dropout: 0.01`, `num_bins: 101`, `vmin/vmax: ±10`;
model_size=5 → `enc_dim 256, mlp_dim 512, latent_dim 512` (common/__init__.py
MODEL_SIZE[5]; num_q stays 5). Checkpoints load with `model_size=5`.

## Epistemic signal choice

TD-MPC2 has no MC-dropout at plan time (model.eval()); the natural ensemble
disagreement is across the num_q=5 Q-heads. We decode all heads
(`two_hot_inv` per head), take std over heads of the TERMINAL bootstrap and
propagate with the same `discount*(1-termination)` factor as the value term
→ same units as value. Elite-averaged per iteration → `epistemic_mean` trace.
EFE arm: score = value + beta*epistemic; value is MAXIMIZED, so +beta =
uncertainty bonus (paper's positive-beta arm), -beta = risk-averse arm.
beta=0 → selection tensor is `value` itself (no add-0 float path), and the
traced value replicates the exact 2-head `randperm` subsample of upstream
`'avg'` → bitwise degeneracy to upstream `_plan()` (checked by
`verify_degeneracy`; also run `--verify-degeneracy` once per task on GPU).

## Depth sweep

Default depth is only 6 (8 for humanoid/dog) — much shallower than our CEM
families. Sweep fixed `--iterations` over **{1, 2, 3, 4, 6, 9, 12}**:
{1,2} expose the undertrained-plan regime, {3,4,6} bracket the default,
{9,12} expose the plateau and any overshoot (MPPI std collapse to min_std +
Q-exploitation can bend the curve down). Halting arm: `--halt-eps 1e-2` with
`--max-iterations 12` so the controller can occupy the whole grid range.
n_min=3 means halting can never fire below 3 iterations — at 500 planner
calls/episode the compute saving is bounded by (12 - iters_mean)/12.

## Metric note (return vs success)

DMControl reward is bounded per step ([0,1]) → episode return in [0, 1000]
(500 steps x repeat 2; reward summed over both repeats,
envs/dmcontrol.py:54-60). `info['success']` is a defaultdict(float) → ALWAYS
0.0 for DMControl (success is meaningful only for Meta-World `mw-*`).
REPORT RETURNS, not success, for all 20 tasks; normalized score = return/10
as in upstream multitask eval (evaluate.py:94).

## The 20 checkpoints (all verified to exist, seeds {1,2,3} available; we use seed 1)

Easy: walker-stand, walker-walk, reacher-easy, cup-catch, pendulum-swingup,
finger-spin, hopper-stand.
Medium: walker-run, cheetah-run, quadruped-walk, fish-swim,
cartpole-swingup-sparse, reacher-hard, finger-turn-hard.
Hard: quadruped-run, acrobot-swingup, hopper-hop, humanoid-walk,
humanoid-run, dog-walk.

## Risks / pre-registered concerns

1. **Shallow default depth (6)**: the improvement curve may saturate by
   iter 3-4 on easy tasks → halting saves little; the interesting signal is
   then the hard tasks (humanoid/dog, default 8). If curves are flat
   everywhere, the TD-MPC2 family becomes a "planning is cheap here"
   negative control — still reportable, but frame accordingly.
2. **Warm-start coupling**: `_prev_mean` carries the previous plan → early
   halting changes the NEXT call's init (unlike our stateless CEM batches).
   Halting effects compound across the episode; this is a property of the
   method, not a bug, but call it out when comparing families.
3. **Policy-prior anchoring**: 24 of 512 samples come from the learned
   policy π; even at iterations=1 the plan is near-policy-optimal → expect a
   high floor at depth 1 (unlike random-init CEM). The depth-1 point is NOT
   comparable to depth-1 in the other families.
4. **Q-head std is epistemic-ish**: 5 heads differ by init + minibatch
   noise, not MC-dropout; disagreement may be small/uniform at convergence
   (5M single-task, fully trained) → beta arm may be a null result. Log the
   trace regardless; it is the per-iteration signal the dEFE section needs.
5. **tensordict/torch version skew**: upstream docker uses torch-nightly
   2.6 + tensordict-nightly; we pin torch 2.5.1 + tensordict 0.6.2. `hf`/
   `nn.Buffer`/`from_modules` all exist in 2.5.1, but `load()` →
   `api_model_conversion` should be smoke-tested on ONE checkpoint first.
6. **Stochastic evaluate.py**: upstream's published eval script runs
   eval_mode=False; our default eval_mode=True will read slightly different
   absolute returns than their README tables. Consistent within our sweep;
   do not compare absolute numbers to the paper without `--stochastic-eval`.
7. **`float()` syncs per iteration** for the halting signal (~12 syncs per
   planner call) — fine at eval scale (500 calls/ep), but do not reuse this
   path for training.
8. **`termination` tensor shape** in `_estimate_value` is
   `[cfg.num_samples, 1]` (tdmpc2.py:127) — fine for dmcontrol
   (episodic=false), but any future maniskill port must keep `num_samples`
   consistent.

## Run recipe (GPU box)

```bash
source $HOME/tdmpc2_venv/env.sh
# degeneracy gate (once per task):
python eval_battery.py --task walker-walk --checkpoint $HOME/tdmpc2_ckpts/dmcontrol/walker-walk-1.pt \
  --iterations 6 --episodes 1 --verify-degeneracy --output /dev/null
# fixed sweep: for k in 1 2 3 4 6 9 12 → --iterations $k --episodes 30
# halting arm: --halt-eps 1e-2 --max-iterations 12 --episodes 30
# beta arms:   --halt-eps 1e-2 --max-iterations 12 --beta {0.1, -0.1} (scale after inspecting epistemic_trace_mean magnitude vs value)
```
