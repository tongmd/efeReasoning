#!/usr/bin/env python3
"""Episode-level subsampler for stable-worldmodel (swm) HDF5 datasets.

Schema (HDF5Writer convention, see stable_worldmodel/data/formats/hdf5.py):
  - per-ROW columns of length total_steps: action, pixels, proprio,
    ep_idx/episode_idx, step_idx, ...  (chunks=(1,)+shape[1:])
  - per-EPISODE columns: ep_len (n_episodes,), ep_offset (n_episodes,)

This tool keeps the FIRST max(1, int(n_episodes * frac)) episodes by unique
episode id order (a deterministic prefix -- matching how previous experiments
defined dataset fractions). Because the kept episodes are a storage prefix,
the kept rows are exactly [0, n_rows): per-row columns are copied with
contiguous slice reads in 20000-row blocks. Per-episode columns (ep_len,
ep_offset) are sliced per-episode and ep_offset is recomputed as
concat([0], cumsum(new_len)[:-1]).

NOTE: a previous buggy version fancy-indexed ALL columns with row indices,
which (a) crashed on ep_len/ep_offset (IndexError: fancy indexing out of
range, since those have length n_episodes not total_steps) and (b) left a
corrupt partial DST behind. This version treats per-episode columns
separately, uses slice copies only, writes to DST.tmp and atomically renames
to DST on success, and verifies the output before declaring victory.

Usage:
    python subsample_h5.py SRC.h5 DST.h5 FRAC [--seed 0] [--force]

Prints on success:
    SUBSAMPLE-OK src=... dst=... eps=X/Y rows=N/M
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import h5py

try:  # register plugin filters (blosc/zstd/...) so compressed sources read fine
    import hdf5plugin  # noqa: F401
except ImportError:
    pass

BLOCK_ROWS = 20000
EP_COLS = ("ep_len", "ep_offset")
EP_ID_CANDIDATES = ("ep_idx", "episode_idx")


def detect_ep_id_col(keys) -> str:
    for cand in EP_ID_CANDIDATES:
        if cand in keys:
            return cand
    raise KeyError(
        f"No episode-id column found (looked for {EP_ID_CANDIDATES}); "
        f"available keys: {sorted(keys)}"
    )


def subsample(src_path: str, dst_path: str, frac: float, force: bool) -> None:
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"FRAC must be in (0, 1], got {frac}")
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"SRC not found: {src_path}")
    if os.path.abspath(src_path) == os.path.abspath(dst_path):
        raise ValueError("SRC and DST must differ")
    if os.path.exists(dst_path) and not force:
        raise FileExistsError(
            f"DST exists: {dst_path} (pass --force to overwrite)"
        )

    tmp_path = dst_path + ".tmp"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    with h5py.File(src_path, "r") as fsrc:
        keys = list(fsrc.keys())
        for col in EP_COLS:
            if col not in keys:
                raise KeyError(f"SRC missing per-episode column '{col}'")

        ep_len = fsrc["ep_len"][:].astype(np.int64)
        ep_offset = fsrc["ep_offset"][:].astype(np.int64)
        n_episodes = len(ep_len)
        total_rows = int(ep_len.sum())

        # sanity: source offsets must be the cumsum of lengths (prefix layout)
        expect_off = np.concatenate(([0], np.cumsum(ep_len)[:-1]))
        if not np.array_equal(ep_offset, expect_off):
            raise ValueError(
                "SRC ep_offset != concat([0], cumsum(ep_len)[:-1]); "
                "episodes are not stored contiguously in order -- "
                "prefix slice copy would be wrong."
            )

        row_keys = [k for k in keys if k not in EP_COLS]
        ep_id_col = detect_ep_id_col(row_keys)
        ep_ids = fsrc[ep_id_col][:]
        unique_ids = np.unique(ep_ids)  # sorted unique episode ids
        if len(unique_ids) != n_episodes:
            raise ValueError(
                f"len(unique {ep_id_col})={len(unique_ids)} != "
                f"len(ep_len)={n_episodes}"
            )

        n_keep = max(1, int(n_episodes * frac))
        kept_ids = unique_ids[:n_keep]
        new_len = ep_len[:n_keep]
        n_rows = int(new_len.sum())
        new_off = np.concatenate(([0], np.cumsum(new_len)[:-1]))

        # verify the first-k-ids == first-k-storage-episodes prefix assumption
        kept_set = set(kept_ids.tolist())
        prefix_ids = set(np.unique(ep_ids[:n_rows]).tolist())
        if prefix_ids != kept_set:
            raise ValueError(
                f"Rows [0, {n_rows}) contain episode ids {sorted(prefix_ids)[:10]}... "
                f"but kept ids are {sorted(kept_set)[:10]}...; storage order does "
                "not follow episode-id order -- prefix slice copy would be wrong."
            )
        if n_rows < total_rows and ep_ids[n_rows] in kept_set:
            raise ValueError("Row boundary check failed: kept episodes not a prefix.")

        # per-row columns must all have length total_rows
        for k in row_keys:
            if fsrc[k].shape[0] != total_rows:
                raise ValueError(
                    f"Per-row column '{k}' has length {fsrc[k].shape[0]}, "
                    f"expected {total_rows}"
                )

        try:
            with h5py.File(tmp_path, "w", libver="latest") as fdst:
                # file-level attrs
                for ak, av in fsrc.attrs.items():
                    fdst.attrs[ak] = av

                # per-episode columns: slice by kept episodes, recompute offsets
                d = fdst.create_dataset(
                    "ep_len", data=new_len.astype(fsrc["ep_len"].dtype)
                )
                for ak, av in fsrc["ep_len"].attrs.items():
                    d.attrs[ak] = av
                d = fdst.create_dataset(
                    "ep_offset", data=new_off.astype(fsrc["ep_offset"].dtype)
                )
                for ak, av in fsrc["ep_offset"].attrs.items():
                    d.attrs[ak] = av

                # per-row columns: contiguous prefix -> chunked slice copy
                for k in row_keys:
                    src_d = fsrc[k]
                    tail = src_d.shape[1:]
                    dst_d = fdst.create_dataset(
                        k,
                        shape=(n_rows,) + tail,
                        maxshape=(None,) + tail,
                        dtype=src_d.dtype,
                        chunks=(1,) + tail,  # HDF5Writer convention
                    )
                    for ak, av in src_d.attrs.items():
                        dst_d.attrs[ak] = av
                    for start in range(0, n_rows, BLOCK_ROWS):
                        end = min(start + BLOCK_ROWS, n_rows)
                        dst_d[start:end] = src_d[start:end]
        except BaseException:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    # verify the tmp file before promoting it to DST
    with h5py.File(tmp_path, "r") as fchk:
        chk_len = fchk["ep_len"][:]
        chk_off = fchk["ep_offset"][:]
        if int(chk_len.sum()) != n_rows:
            raise AssertionError(
                f"verify failed: ep_len.sum()={int(chk_len.sum())} != rows={n_rows}"
            )
        if not np.array_equal(
            chk_off.astype(np.int64),
            np.concatenate(([0], np.cumsum(chk_len.astype(np.int64))[:-1])),
        ):
            raise AssertionError("verify failed: ep_offset != cumsum(ep_len) prefix")
        for k in fchk.keys():
            if k in EP_COLS:
                continue
            if fchk[k].shape[0] != n_rows:
                raise AssertionError(
                    f"verify failed: column '{k}' length {fchk[k].shape[0]} != {n_rows}"
                )

    os.replace(tmp_path, dst_path)
    print(
        f"SUBSAMPLE-OK src={src_path} dst={dst_path} "
        f"eps={n_keep}/{n_episodes} rows={n_rows}/{total_rows}"
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Episode-level subsampler for swm HDF5 datasets "
        "(keeps a deterministic prefix of episodes)."
    )
    p.add_argument("src", help="source .h5 dataset")
    p.add_argument("dst", help="destination .h5 dataset")
    p.add_argument("frac", type=float, help="fraction of episodes to keep, in (0, 1]")
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="accepted for CLI compatibility; unused (episode selection is a "
        "deterministic prefix by episode-id order)",
    )
    p.add_argument(
        "--force", action="store_true", help="overwrite DST if it already exists"
    )
    args = p.parse_args(argv)
    try:
        subsample(args.src, args.dst, args.frac, args.force)
    except Exception as e:
        print(f"SUBSAMPLE-FAIL: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
