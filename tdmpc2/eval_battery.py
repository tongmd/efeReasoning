#!/usr/bin/env python3
"""Evaluation battery driver for the instrumented TD-MPC2 planner.

Mirrors the env creation + episode loop of upstream tdmpc2/evaluate.py
(lines 53-97) without the hydra runtime, and adds the paper's planner
instrumentation (fixed-depth sweep / adaCost halting / EFE beta arm).

Writes ONE JSON line per run to --output (append), schema:
  {task, mode, iterations_mean, return_mean, return_std,
   halt_iters_hist, epistemic_trace_mean, ...extras}

Examples (single-task 5M DMControl checkpoints, model_size=5):
  # fixed-depth point of the sweep
  python eval_battery.py --task walker-walk \
      --checkpoint $HOME/tdmpc2_ckpts/dmcontrol/walker-walk-1.pt \
      --iterations 4 --episodes 30 --seed 1 --output results.jsonl
  # adaCost halting
  python eval_battery.py --task walker-walk \
      --checkpoint $HOME/tdmpc2_ckpts/dmcontrol/walker-walk-1.pt \
      --halt-eps 1e-2 --episodes 30 --seed 1 --output results.jsonl
  # EFE beta arm (uncertainty bonus; use negative beta for penalty arm)
  python eval_battery.py ... --halt-eps 1e-2 --beta 0.1

Env notes (from upstream sources):
  - DMControl action repeat = 2 (envs/dmcontrol.py:57-59), episode length =
    500 env steps (Timeout, envs/dmcontrol.py:110) -> 500 planner calls/ep.
  - Upstream evaluate.py:80 calls act() WITHOUT eval_mode (i.e. stochastic
    action + exploration noise), while the trainer eval uses eval_mode=True
    (trainer/online_trainer.py:37). We default to eval_mode=True
    (deterministic, lower variance); pass --stochastic-eval to match
    evaluate.py exactly.
"""

import os
os.environ['MUJOCO_GL'] = os.getenv('MUJOCO_GL', 'egl')
os.environ.setdefault('WANDB_MODE', 'disabled')

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

# Inner package dir of the upstream repo (contains tdmpc2.py, common/, envs/).
TDMPC2_ROOT = os.environ.get('TDMPC2_ROOT', os.path.expanduser('~/tdmpc2/tdmpc2'))
sys.path.insert(0, TDMPC2_ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from omegaconf import OmegaConf

from common import MODEL_SIZE                      # common/__init__.py
from common.parser import cfg_to_dataclass        # common/parser.py:12
from common.seed import set_seed
from envs import make_env                          # envs/__init__.py:58
from plan_instrumented import InstrumentedTDMPC2, verify_degeneracy


def build_cfg(args):
    """Replicates common.parser.parse_cfg (parser.py:29-80) for the
    single-task/state/non-episodic eval path, without hydra's runtime
    (parse_cfg needs hydra.utils.get_original_cwd())."""
    cfg = OmegaConf.load(os.path.join(TDMPC2_ROOT, 'config.yaml'))
    cfg.pop('defaults', None)  # hydra-only key
    cfg.task = args.task
    cfg.obs = 'state'
    cfg.episodic = False
    cfg.checkpoint = args.checkpoint
    cfg.eval_episodes = args.episodes
    cfg.seed = args.seed
    cfg.model_size = args.model_size
    cfg.compile = False          # REQUIRED by InstrumentedTDMPC2
    cfg.save_video = False
    cfg.mpc = True
    cfg.enable_wandb = False
    # -- parse_cfg equivalents --
    cfg.work_dir = args.work_dir
    cfg.task_title = cfg.task.replace('-', ' ').title()
    cfg.bin_size = (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)
    for k, v in MODEL_SIZE[cfg.model_size].items():   # model_size=5: enc 256/mlp 512/latent 512 (num_q stays 5)
        cfg[k] = v
    cfg.multitask = False
    cfg.task_dim = 0
    cfg.tasks = [cfg.task]
    return cfg_to_dataclass(cfg)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', required=True)
    p.add_argument('--checkpoint', required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--iterations', type=int, default=None,
                   help='fixed planning depth (halting OFF); sweep grid value')
    g.add_argument('--halt-eps', type=float, default=None,
                   help='enable adaCost halting with this eps (protocol: 1e-2)')
    p.add_argument('--beta', type=float, default=0.0,
                   help='EFE arm: score = value + beta*epistemic (+bonus/-penalty)')
    p.add_argument('--episodes', type=int, default=30)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--model-size', type=int, default=5)
    p.add_argument('--max-iterations', type=int, default=None,
                   help='iteration cap in halting mode (default: upstream cfg.iterations, post action-dim heuristic)')
    p.add_argument('--halt-patience', type=int, default=2)
    p.add_argument('--halt-min-iters', type=int, default=3)
    p.add_argument('--halt-ema-alpha', type=float, default=0.5)
    p.add_argument('--stochastic-eval', action='store_true',
                   help='act with eval_mode=False, matching upstream evaluate.py:80')
    p.add_argument('--verify-degeneracy', action='store_true',
                   help='bitwise-check instrumented vs upstream _plan on the first obs, then continue')
    p.add_argument('--output', default='results.jsonl')
    p.add_argument('--work-dir', default='/tmp/tdmpc2_eval_work')
    args = p.parse_args()

    assert torch.cuda.is_available(), 'TD-MPC2 hardcodes cuda:0 (tdmpc2.py:21)'
    cfg = build_cfg(args)
    set_seed(cfg.seed)

    env = make_env(cfg)  # sets cfg.obs_shape/action_dim/episode_length (envs/__init__.py:76-82)
    agent = InstrumentedTDMPC2(cfg)
    agent.load(cfg.checkpoint)

    halting = args.halt_eps is not None
    if halting:
        agent.configure_planner(
            halt_enabled=True, halt_eps=args.halt_eps,
            halt_patience=args.halt_patience, halt_min_iters=args.halt_min_iters,
            halt_ema_alpha=args.halt_ema_alpha, efe_beta=args.beta,
            max_iterations=args.max_iterations,  # None -> cfg.iterations (incl. +2 heuristic)
        )
        mode = f'halt-eps{args.halt_eps:g}'
    else:
        agent.configure_planner(halt_enabled=False, efe_beta=args.beta,
                                max_iterations=args.iterations)
        mode = f'fixed-{args.iterations}'
    if args.beta != 0.0:
        mode += f'-beta{args.beta:g}'

    if args.verify_degeneracy:
        assert not halting and args.beta == 0.0 and args.iterations == agent.cfg.iterations, \
            'degeneracy check requires halting off, beta=0, iterations == cfg.iterations'
        obs0 = env.reset()
        d = verify_degeneracy(agent, obs0, t0=True, task=None)
        print(f'[degeneracy] OK, max|diff|={d}')

    # ---- episode loop, mirrors evaluate.py:71-97 ----
    ep_returns, ep_successes = [], []
    halt_iters, epi_traces, val_traces = [], [], []
    eval_mode = not args.stochastic_eval
    for ep in range(args.episodes):
        obs, done, ep_reward, t = env.reset(), False, 0, 0
        while not done:
            action = agent.act(obs, t0=t == 0, eval_mode=eval_mode, task=None)
            pi = agent.last_plan_info
            halt_iters.append(pi['iters_used'])
            epi_traces.append(pi['epistemic_mean'])
            val_traces.append(pi['elite_value_mean'])
            obs, reward, done, info = env.step(action)
            ep_reward += reward
            t += 1
        ep_returns.append(float(ep_reward))
        ep_successes.append(float(info['success']))
        print(f'[{args.task}|{mode}] ep {ep}: R={ep_returns[-1]:.1f} '
              f'iters_mean={np.mean(halt_iters):.2f}')

    def trace_mean(traces):
        """Mean per iteration index over all planner calls (ragged-safe)."""
        L = max(len(tr) for tr in traces)
        out = []
        for i in range(L):
            vals = [tr[i] for tr in traces if len(tr) > i]
            out.append(float(np.mean(vals)))
        return out

    hist = {}
    for k in halt_iters:
        hist[str(k)] = hist.get(str(k), 0) + 1

    row = {
        'task': args.task,
        'mode': mode,
        'iterations_mean': float(np.mean(halt_iters)),
        'return_mean': float(np.mean(ep_returns)),
        'return_std': float(np.std(ep_returns)),
        'halt_iters_hist': hist,
        'epistemic_trace_mean': trace_mean(epi_traces),
        # extras
        'elite_value_trace_mean': trace_mean(val_traces),
        'success_mean': float(np.mean(ep_successes)),
        'episodes': args.episodes,
        'seed': args.seed,
        'beta': args.beta,
        'halt_eps': args.halt_eps,
        'max_iterations': int(agent.max_iterations) if agent.max_iterations is not None else int(agent.cfg.iterations),
        'eval_mode': eval_mode,
        'checkpoint': args.checkpoint,
        'plan_calls': len(halt_iters),
    }
    with open(args.output, 'a') as f:
        f.write(json.dumps(row) + '\n')
    print(json.dumps({k: row[k] for k in
                      ('task', 'mode', 'iterations_mean', 'return_mean', 'return_std')}))


if __name__ == '__main__':
    main()
