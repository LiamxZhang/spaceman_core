"""Re-expose archived poses to collect sparse ranges without relabelling or changing RGB."""

import argparse
import json
from pathlib import Path

import numpy as np

from stage1.capture.server import partitions
from .generate import SCHEMA
from .range_store import merge_ranges, save_scan
from .ranging import beam_args, beams_from, calibration
from .runtime import worker


def check_replay(root, index, rows, batch):
    ids = index["sample_id"][rows]
    if tuple(ids) != batch.sample_id:
        raise ValueError("replay ID mismatch")
    for field, key in (
        ("base_world", "self_state"),
        ("target_world", "target_world"),
        ("goal_world", "goal_world"),
    ):
        np.testing.assert_allclose(
            batch.truth[field], index[key][rows], atol=1e-5, rtol=0
        )
    for shard in np.unique(index["shard"][rows]):
        directory = root / shard
        old = json.loads((directory / "manifest.json").read_text())
        if calibration(old) != calibration(batch.metadata) or any(
            old[k] != batch.metadata[k]
            for k in ("scene", "carrier", "target", "backend")
        ):
            raise ValueError("camera or scene mismatch during range replay")
        j = np.flatnonzero(index["shard"][rows] == shard)
        slots = index["slot"][np.asarray(rows)[j]]
        with np.load(directory / "truth.npz", allow_pickle=False) as truth:
            np.testing.assert_array_equal(truth["sample_id"][slots], ids[j])
            for k in ("camera_pos", "camera_lookat", "camera_up", "arm_q"):
                np.testing.assert_allclose(
                    batch.truth[k][j], truth[k][slots], atol=1e-5, rtol=0
                )
        for pos, slot in zip(j, slots):
            row = old["rows"][slot]
            if (
                row["sample_id"] != ids[pos]
                or row["sha256"] != index["sha256"][rows[pos]]
            ):
                raise ValueError("archived RGB manifest mismatch")


def backfill(c, root, folder, rank, world, beams):
    with np.load(root / "index.npz", allow_pickle=False) as z:
        index = {
            k: z[k]
            for k in (
                "sample_id",
                "shard",
                "slot",
                "self_state",
                "target_world",
                "goal_world",
                "sha256",
            )
        }
    ids = index["sample_id"]
    for number, (rows, slots) in enumerate(partitions(len(ids), rank, world, c.n)):
        names = ids[rows].tolist() + [f"pad-{i}" for i in range(len(slots) - len(rows))]
        batch = c.capture(
            names,
            index["self_state"][slots],
            index["target_world"][slots],
            with_depth=True,
        ).prefix(len(rows))
        check_replay(root, index, rows, batch)
        save_scan(batch, folder, number, rows, beams)
        if number % 10 == 0:
            print(
                f"rank {rank} scanned batch {number} through sample {rows[-1]}",
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--envs-per-gpu", type=int, default=4)
    beam_args(p)
    args = p.parse_args()
    header = json.loads((args.data / "dataset.json").read_text())
    if header["version"] != SCHEMA or args.envs_per_gpu < 1:
        p.error("require a Stage 1 vision dataset and positive environment count")
    beams = beams_from(args, header["size"])
    with worker(args.out) as w:
        collector = w.collector(args.envs_per_gpu, header["size"])
        backfill(collector, args.data, w.folder, w.rank, w.world, beams)
        w.sync()
        if w.rank == 0:
            merge_ranges(args.data, args.out, beams)


if __name__ == "__main__":
    main()
