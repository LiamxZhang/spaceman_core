"""Compare three static plans on exactly the samples and predictions of a closed-loop run."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from stage1.capture.server import partitions
from stage1.vision.runtime import worker, write_json
from stage2.expert import compose, errors, inverse


def read_rows(root):
    return [
        json.loads(line)
        for path in sorted(root.glob("rank_*/results.jsonl"))
        for line in path.read_text().splitlines()
    ]


def load_cases(data, loop):
    """Join by ID, restoring the original split order before GPU partitioning."""
    summary = json.loads((loop / "summary.json").read_text())
    count = summary["count"]
    if not summary["closed_loop"] or count < 1:
        raise ValueError("--loop must be a completed closed-loop evaluation")
    with np.load(data / "index.npz", allow_pickle=False) as index:
        rows = np.flatnonzero(index["split"] == summary["split"])[:count]
        keys = ("sample_id", "delta", "initial_tcp", "grasp", "labels")
        cases = {key: index[key][rows] for key in keys}
    ids = cases["sample_id"].tolist()
    previous = read_rows(loop)
    if len(set(ids)) != count or sorted(ids) != sorted(
        r["sample_id"] for r in previous
    ):
        raise ValueError("evaluation IDs do not match the dataset split and count")
    by_id = {r["sample_id"]: r for r in previous}
    cases["previous"] = [by_id[key] for key in ids]
    if sum(r["valid"] for r in previous) != summary["valid"]["count"]:
        raise ValueError("original valid count disagrees with summary.json")

    positions = {key: i for i, key in enumerate(ids)}
    cases["pred"] = np.empty((count, 12, 6), dtype=np.float64)
    cases["world"] = np.empty((count, 12, 7), dtype=np.float64)
    seen = set()
    for path in sorted(loop.glob("rank_*/predictions_*.npz")):
        with np.load(path, allow_pickle=False) as z:
            batch = z["sample_id"].tolist()
            if (
                len(set(batch)) != len(batch)
                or seen.intersection(batch)
                or not set(batch) <= positions.keys()
            ):
                raise ValueError(f"duplicate or foreign sample IDs in {path}")
            seen.update(batch)
            idx = [positions[key] for key in batch]
            np.testing.assert_array_equal(z["initial_tcp"], cases["initial_tcp"][idx])
            np.testing.assert_array_equal(
                z["target"], cases["labels"][idx].reshape(-1, 12, 6)
            )
            np.testing.assert_array_equal(
                z["valid"], [by_id[key]["valid"] for key in batch]
            )
            for key, field in (("pred", "prediction"), ("world", "tcp_world")):
                value = z[field]
                if value.shape != cases[key][idx].shape or not np.isfinite(value).all():
                    raise ValueError(f"invalid {field} in {path}")
                cases[key][idx] = value
    if seen != set(ids):
        raise ValueError("missing saved predictions in --loop/rank_*/predictions_*.npz")
    return cases


def endpoint_state(initial, tool, endpoint):
    """Reconstruct the link pose from the predicted world TCP alone."""
    return dict(
        tcp=initial,
        tool=tool,
        grasp=endpoint,
        reference=compose(endpoint, inverse(tool)),
    )


def diagnose(paths, i):
    ik_fail = (np.flatnonzero(~paths["ik"][i]) + 1).tolist()
    jump = float(paths["jump"][i])
    reasons = []
    if ik_fail:
        reasons.append("ik")
    if jump > 0.5:
        reasons.append("jump")
    if not reasons and not paths["bounded"][i]:
        reasons.append("joint_limit")
    # The full planner parks rejected configurations before dense checks.
    # A deviation measured on a parked arm does not describe its proposed path.
    checked = not reasons
    if checked:
        if paths["collision"][i]:
            reasons.append("collision")
        if paths["deviation"][i] > 0.01:
            reasons.append("deviation")
    if bool(paths["valid"][i]) != (not reasons):
        raise RuntimeError("diagnostics out of sync with planning thresholds")
    return dict(
        valid=bool(paths["valid"][i]),
        reasons=reasons,
        ik_failed_points=ik_fail,
        max_jump_rad=jump,
        standoff_mm=float(paths["standoff"][i] * 1000),
        deviation_mm=float(paths["deviation"][i] * 1000) if checked else None,
    )


def compare_batch(scene, cases, slots, n, adaptive):
    from stage2.planning import plan, plan_prediction

    task = scene.task
    start = task.gsim.scene.t

    def reset():
        _, truth = scene.capture(cases["delta"][slots], render=False)
        for key, field in (("tcp", "initial_tcp"), ("grasp", "grasp")):
            np.testing.assert_allclose(
                truth[key], cases[field][slots], atol=1e-5, rtol=0
            )
        return truth

    # Reproduce the original evaluation first, including final approach alignment.
    truth = reset()
    b = plan_prediction(task, truth["tcp"], truth["tool"], cases["pred"][slots])
    old_world = cases["world"][slots]
    distance, angle = errors(b["tcp_world"].reshape(-1, 7), old_world.reshape(-1, 7))
    if distance.max() > 1e-5 or angle.max() > 1e-5:
        raise ValueError("replayed B waypoints disagree with saved loop trajectories")

    a = plan(task, reset(), adaptive=adaptive)
    truth = reset()
    endpoint = b["tcp_world"][:, -1]
    state = endpoint_state(truth["tcp"], truth["tool"], endpoint)
    c = plan(task, state, adaptive=adaptive)
    np.testing.assert_allclose(errors(c["tcp_world"][:, -1], endpoint), 0, atol=1e-7)
    if task.gsim.scene.t != start:
        raise RuntimeError("physics advanced during planning comparison")

    rows = []
    for i, idx in enumerate(slots[:n]):
        old = cases["previous"][idx]
        mismatch = [
            key
            for key, value in (
                ("valid", b["valid"][i]),
                ("collision", b["collision"][i]),
                ("ik_ok", b["ik"][i].all()),
            )
            if bool(value) != old[key]
        ]
        rows.append(
            dict(
                sample_id=old["sample_id"],
                original_valid=old["valid"],
                replay_mismatch=mismatch,
                endpoint_mm=old["endpoint_mm"],
                A=diagnose(a, i),
                B=diagnose(b, i),
                C=diagnose(c, i),
            )
        )
    return rows


def summarize(rows):
    def ids(condition):
        return [r["sample_id"] for r in rows if condition(r)]

    result = dict(
        count=len(rows),
        original_B_valid=sum(r["original_valid"] for r in rows),
        replay_mismatch=ids(lambda r: r["replay_mismatch"]),
        B_fail_C_pass=ids(lambda r: not r["B"]["valid"] and r["C"]["valid"]),
        B_pass_C_fail=ids(lambda r: r["B"]["valid"] and not r["C"]["valid"]),
        both_failed=ids(lambda r: not r["B"]["valid"] and not r["C"]["valid"]),
    )
    for group in "ABC":
        result[group] = dict(
            valid=sum(r[group]["valid"] for r in rows),
            rejected_by=dict(
                Counter(reason for r in rows for reason in r[group]["reasons"])
            ),
        )
    return result


def compare(w, args):
    import torch
    from stage2.scene import HandoffScene
    from stage2.supervised_data import read_header

    header = read_header(args.data)
    cases = load_cases(args.data, args.loop)
    count = len(cases["sample_id"])
    size = min(args.envs_per_gpu, (count + w.world - 1) // w.world)
    scene = HandoffScene(w, size, header["size"], header["renderer"])
    with torch.no_grad(), (w.folder / "results.jsonl").open("w") as log:
        for indices, slots in partitions(count, w.rank, w.world, size):
            rows = compare_batch(
                scene, cases, slots, len(indices), header["adaptive_standoff"]
            )
            for row in rows:
                log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            print(f"rank {w.rank} checked {len(rows)} paired samples", flush=True)
    w.sync()
    if w.rank != 0:
        return
    rows = sorted(read_rows(w.out), key=lambda r: r["sample_id"])
    if [r["sample_id"] for r in rows] != sorted(cases["sample_id"].tolist()):
        raise RuntimeError("missing or duplicated comparison rows")
    report = summarize(rows)
    report.update(
        data=str(args.data),
        loop=str(args.loop),
        adaptive_standoff=header["adaptive_standoff"],
    )
    write_json(w.out / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if report["replay_mismatch"]:
        print(
            "WARNING: B differs from the saved run. Check replay_mismatch before interpreting changes."
        )
    with (w.out / "exceptions.jsonl").open("w") as log:
        for row in rows:
            if row["replay_mismatch"] or not all(row[g]["valid"] for g in "ABC"):
                log.write(json.dumps(row, allow_nan=False) + "\n")
                status = ["+".join(row[g]["reasons"]) or "pass" for g in "ABC"]
                print(
                    row["sample_id"],
                    *[f"{g}={v}" for g, v in zip("ABC", status)],
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--loop", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--envs-per-gpu", type=int, default=16)
    args = parser.parse_args()
    if args.envs_per_gpu < 1:
        parser.error("expected positive --envs-per-gpu")
    with worker(args.out) as w:
        compare(w, args)


if __name__ == "__main__":
    main()
