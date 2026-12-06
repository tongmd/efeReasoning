"""Evaluation with optional online predictor adaptation (rounds protocol).

Derived from eval.py; differences:
  * policy is OnlineWorldModelPolicy carrying an OnlineAdapter (online_adapter.py);
  * the cfg.eval.num_eval episodes are evaluated in nR = num_eval / online.round_size
    sequential rounds of round_size parallel envs, with the (possibly adapting)
    model persisting across rounds — continual test-time training;
  * with online.round_size == num_eval and online.updates_per_block == 0 the
    protocol degenerates to eval.py exactly (equivalence gate);
  * per-round successes and adaptation telemetry go to online.log_file (JSONL).

Episode sampling, preprocessing, solver/evaluator instantiation are verbatim
from eval.py (same RNG draws for the same seed).
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import time
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm

from online_adapter import OnlineAdapter, OnlineWorldModelPolicy


def img_transform(cfg):
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )
    return transform


def get_episodes_length(dataset, episodes):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"

    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_dataset(cfg, dataset_name):
    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    dataset = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=cfg.dataset.keys_to_cache,
        cache_dir=dataset_path,
    )
    return dataset


@hydra.main(version_base=None, config_path="./config/eval", config_name="reacher_online")
def run(cfg: DictConfig):
    """Run evaluation with online model adaptation (rounds protocol)."""
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "Planning horizon must be smaller than or equal to eval_budget"
    assert cfg.eval.num_eval % cfg.online.round_size == 0, (
        "num_eval must be divisible by online.round_size"
    )
    assert cfg.policy != "random", "online eval requires a world-model policy"

    n_rounds = cfg.eval.num_eval // cfg.online.round_size

    # pin ALL torch RNG (MC-dropout in the EFE evaluator draws from the global
    # generator; without this the runs are unreproducible run-to-run)
    torch.manual_seed(cfg.seed)

    # create world environment (round_size parallel envs)
    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))

    # create the transform
    transform = {
        "pixels": img_transform(cfg),
        "goal": img_transform(cfg),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    # normalization stats & anchor buffer must come from the MODEL'S TRAINING
    # dataset (online.anchor_dataset), which may differ from the eval dataset
    # (e.g. lewm_twpart evaluated on full tworoom episodes/goals)
    stats_name = cfg.online.get("anchor_dataset") or cfg.eval.dataset_name
    stats_dataset = (
        get_dataset(cfg, stats_name)
        if stats_name != cfg.eval.dataset_name
        else dataset
    )
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(dataset.get_col_data(col_name), return_index=True)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor

        if col != "action":
            process[f"goal_{col}"] = process[col]

    # -- model / evaluator / solver (as in eval.py)
    model = swm.wm.utils.load_pretrained(cfg.policy)
    model = model.to("cuda")
    model = model.eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    config = swm.PlanConfig(**cfg.plan_config)
    evaluator = hydra.utils.instantiate(cfg.evaluator, model=model)
    solver = hydra.utils.instantiate(cfg.solver, cost=evaluator)

    adapter = OnlineAdapter(
        model=model,
        evaluator=evaluator,
        cfg=cfg.online,
        dataset_name=stats_name,
        cache_dir=cfg.cache_dir or None,
        seed=cfg.seed,
        device="cuda",
        log_file=cfg.online.get("log_file"),
        img_size=cfg.eval.img_size,
    )
    adapter.build_dataset_stats()
    adapter.world = world

    policy = OnlineWorldModelPolicy(
        solver=solver, config=config, process=process, transform=transform,
        adapter=adapter,
    )

    results_path = Path(swm.data.utils.get_cache_dir(), cfg.policy).parent

    # sample the episodes and the starting indices (verbatim from eval.py)
    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )

    valid_mask = dataset.get_col_data("step_idx") <= max_start_per_row

    # optional region-goal filter: keep only starts whose GOAL state (the row
    # goal_offset_steps ahead, same episode by the mask above) lands inside
    # the region {col[d] > min[d] for all d}
    gr = cfg.eval.get("goal_region")
    if gr is not None and gr.get("col") is not None:
        col = np.asarray(dataset.get_col_data(gr.col), dtype=float)
        col2 = col.reshape(len(col), -1)
        in_region = np.ones(len(col), dtype=bool)
        if gr.get("min") is not None:
            gmin = np.asarray(list(gr.min), dtype=float).reshape(1, -1)
            in_region &= (col2 > gmin).all(axis=1)
        if gr.get("max") is not None:
            gmax = np.asarray(list(gr.max), dtype=float).reshape(1, -1)
            in_region &= (col2 <= gmax).all(axis=1)
        off = int(cfg.eval.goal_offset_steps)
        goal_ok = np.zeros(len(col), dtype=bool)
        goal_ok[: len(col) - off] = in_region[off:]
        valid_mask &= goal_ok
        print(f"goal_region filter {gr.col} min={gr.get('min')} max={gr.get('max')}: "
              f"{valid_mask.sum()} region-goal starting points")
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), "valid starting points found for evaluation.")

    g = np.random.default_rng(cfg.seed)
    random_episode_indices = g.choice(
        len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False
    )

    random_episode_indices = np.sort(valid_indices[random_episode_indices])

    print(random_episode_indices)

    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]

    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

    results_path.mkdir(parents=True, exist_ok=True)

    # -- rounds loop: model (and optimizer state) persist across rounds
    rs = cfg.online.round_size
    all_success = []
    round_rates = []
    action_space_set = False

    start_time = time.time()
    for r in range(n_rounds):
        sl = slice(r * rs, (r + 1) * rs)

        # fresh per-round policy state (buffers, warm-start); same objects
        world.set_policy(policy)
        policy._next_init = None
        if not action_space_set:
            low = world.envs.envs[0].action_space.low
            high = world.envs.envs[0].action_space.high
            adapter.set_action_bounds(low, high)
            action_space_set = True

        adapter.start_round(r, rs)
        metrics_r = world.evaluate(
            dataset=dataset,
            start_steps=eval_start_idx[sl].tolist(),
            goal_offset=cfg.eval.goal_offset_steps,
            eval_budget=cfg.eval.eval_budget,
            episodes_idx=eval_episodes[sl].tolist(),
            callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        )
        adapter.end_round(metrics_r["episode_successes"])
        all_success.extend(list(np.asarray(metrics_r["episode_successes"]).ravel()))
        round_rates.append(float(metrics_r["success_rate"]))
        print(f"round {r}: {metrics_r['success_rate']:.1f} "
              f"({int(np.sum(metrics_r['episode_successes']))}/{rs})")

    end_time = time.time()
    adapter.close()

    metrics = {
        "success_rate": float(np.sum(all_success)) / len(all_success) * 100.0,
        "round_rates": round_rates,
        "episode_successes": np.asarray(all_success, dtype=bool),
        "n_updates": adapter.n_updates,
    }
    print(metrics)

    results_path = results_path / cfg.output.filename
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("a") as f:
        f.write("\n")

        f.write("==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write("\n")

        f.write("==== RESULTS ====\n")
        f.write(f"metrics: {metrics}\n")
        f.write(f"evaluation_time: {end_time - start_time} seconds\n")


if __name__ == "__main__":
    run()
