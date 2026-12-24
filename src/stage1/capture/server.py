"""torchrun worker for Stage 1. Import torch and Genesis only after rank isolation."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import subprocess
from time import perf_counter


def bind_device(env):
    """Expose one logical CUDA device, respecting scheduler-provided ordering."""
    local = int(env.get("LOCAL_RANK", "0"))
    workers = int(env.get("LOCAL_WORLD_SIZE", "1"))
    visible = env.get("CUDA_VISIBLE_DEVICES")
    ids = (
        [str(i) for i in range(workers)]
        if visible is None
        else [i.strip() for i in visible.split(",") if i.strip()]
    )
    if not 0 <= local < workers <= len(ids) or len(set(ids)) != len(ids) or "-1" in ids:
        raise ValueError(f"Cannot assign {workers} distinct GPUs from {visible!r}")
    gpu = ids[local]
    env["CUDA_VISIBLE_DEVICES"] = gpu
    # EGL has its own physical enumeration. Allow a separate list on clusters.
    egl = env.get("STAGE1_EGL_DEVICES")
    if egl:
        devices = egl.split(",")
        if len(devices) < workers or not devices[local].strip().isdigit():
            raise ValueError("Provide one numeric STAGE1_EGL_DEVICES index per local worker")
        env["EGL_DEVICE_ID"] = devices[local].strip()
    elif gpu.isdigit():
        env["EGL_DEVICE_ID"] = gpu
    return gpu


def load_states(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        ids, base, target = (data[k] for k in ("sample_id", "base_world", "target_world"))
    if (
        ids.ndim != 1
        or not ids.size
        or ids.dtype.kind != "U"
        or any(not i.strip() or "\0" in i for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("The entire source needs unique, nonempty Unicode sample_id values")
    for poses in (base, target):
        if (
            poses.shape != (len(ids), 7)
            or not np.isfinite(poses).all()
            or not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, rtol=0, atol=1e-5)
        ):
            raise ValueError("Expected finite N x 7 xyz, unit wxyz poses")
    return ids, base, target


def partitions(total, rank, world, batch):
    """Round-robin global rows. Repeat only the last valid pose for a short tail."""
    for start in range(rank, total, batch * world):
        rows = list(range(start, min(total, start + batch * world), world))
        yield rows, rows + [rows[-1]] * (batch - len(rows))


def capture_shards(c, source, rank, world, out):
    ids, base, target = source
    valid = padded = 0
    for number, (rows, slots) in enumerate(partitions(len(ids), rank, world, c.n)):
        valid += len(rows)
        padded += len(slots) - len(rows)
        names = ids[rows].tolist()
        for slot in range(len(rows), c.n):
            name = f"__pad_{slot}"
            while name in names:
                name += "_"
            names.append(name)
        data = c.capture(names, base[slots], target[slots]).prefix(len(rows))
        data.metadata.update(rank=rank, world_size=world)
        for row, original in zip(data.metadata["rows"], rows):
            row["source_row"] = original
            if row["sample_id"] != ids[original]:
                raise RuntimeError("Output ID disagrees with source")
        data.save(out / f"batch_{number:06d}")
    return valid, padded


def image_probe(rgb, device, distributed):
    """Check resolution, encoder, head and gradient reduction. No optimizer or labels."""
    import torch
    from torch.nn.parallel import DistributedDataParallel
    from RL.policies.image_encoders import SimpleCNNEncoder
    from stage1.offline.model import Predictor
    from stage1.offline.trajectory import Codec

    x = torch.as_tensor(rgb, device=device).float().div_(255)
    dim = Codec("analytic").dim
    encoder = SimpleCNNEncoder(tuple(x.shape[1:]), feature_dim=128)
    # Symmetric dummy statistics keep the probe head at unit scale.
    unit = torch.ones(dim)
    model = Predictor(encoder, 128, torch.stack([-unit, unit])).to(device)
    if distributed:
        model = DistributedDataParallel(model, device_ids=[0] if device.type == "cuda" else None)
    y = model(x)
    if tuple(y.shape) != (len(x), dim):
        raise RuntimeError("Unexpected prediction shape")
    y.square().mean().backward()
    gradients = [p.grad.norm() for p in model.parameters()]
    norm = torch.stack(gradients).norm()
    if not torch.isfinite(norm) or norm <= 0:
        raise RuntimeError("Nonfinite or missing image gradients")
    return dict(
        input=list(x.shape),
        output=list(y.shape),
        gradient_norm=float(norm),
        ddp=distributed,
        source="synthetic" if device.type == "cpu" else "BatchRenderer",
    )


def gpu_identity(torch):
    props = torch.cuda.get_device_properties(0)
    uuid = getattr(props, "uuid", None)
    if uuid is None:
        # Older torch versions do not expose device UUIDs.
        try:
            text = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,gpu_uuid",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=10,
            )
            uuid = next(
                (
                    s.split(",")[1].strip()
                    for s in text.splitlines()
                    if s.split(",")[0].strip() == str(os.getpid())
                ),
                None,
            )
        except (OSError, subprocess.SubprocessError):
            pass
    return dict(
        gpu_name=props.name,
        gpu_uuid=str(uuid) if uuid else None,
        total_MiB=props.total_memory // 2**20,
    )


def run_gpu(args, rank, world, out, sync, report, source):
    import numpy as np
    import torch
    from .checks import check_rgb, sample_states, step_counts, validate
    from .collector import Collector

    with step_counts() as steps:
        # Serialize first-use compilation and shared on-disk caches.
        for owner in range(world):
            if owner == rank:
                start = perf_counter()
                c = Collector(args.envs, args.size, backend="madrona")
                report["build_s"] = perf_counter() - start
                print(f"[rank {rank}] BatchRenderer built on {report['gpu_name']}", flush=True)
            sync()
        report["startup_steps"] = steps.copy()
        baseline = steps.copy()
        t = c.scene.t
        seed = args.seed + rank
        # Inspect all slots, including those outside the smaller CNN probe.
        ids, b, target = sample_states(c, c.n, seed)
        first = c.capture(ids, b, target)
        report["camera"] = {
            k: first.metadata[k]
            for k in ("camera", "K", "clipping_m", "image_shape", "light", "genesis", "renderer")
        }
        order = np.roll(np.arange(c.n), 1)
        swapped_ids = tuple(ids[j] for j in order)
        moved = c.capture(swapped_ids, b[order], target[order])
        np.testing.assert_array_equal(moved.sample_id, swapped_ids)
        report["slot_swap_rgb"] = check_rgb(moved, first.rgb[order], "slot swap", strict=args.check)
        if report["slot_swap_rgb"]["mismatches"]:
            print(
                f"[rank {rank}] slot swap RGB variance recorded in performance mode: "
                f"{report['slot_swap_rgb']}",
                flush=True,
            )
        print(f"[rank {rank}] slot swap RGB {report['slot_swap_rgb']}", flush=True)
        np.testing.assert_array_equal(
            moved.truth["target_in_base"], first.truth["target_in_base"][order]
        )
        if len({r["sha256"] for r in first.metadata["rows"]}) != c.n:
            raise RuntimeError("Duplicate images during random per-slot test")
        report["verified_slots"] = c.n
        report["probe_rgb_sha256"] = first.metadata["rows"][0]["sha256"]
        from PIL import Image

        Image.fromarray(first.rgb[0].transpose(1, 2, 0)).save(out / "preview.png")
        del moved
        if args.probe:
            report["probe"] = image_probe(
                first.rgb[: args.probe], torch.device("cuda:0"), world > 1
            )
        del first
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if source is None:
            data = sample_states(c, args.batches * c.n, seed + world)
        torch.cuda.synchronize()
        sync()
        start = perf_counter()
        times = []
        memory = []
        digests = set()
        if source is not None:
            count, padding = capture_shards(c, source, rank, world, out)
            report["padding"] = padding
        else:
            count = args.batches * c.n
            for offset in range(0, count, c.n):
                batch = c.capture(*(a[offset : offset + c.n] for a in data))
                times.append([batch.metadata[k] for k in ("state_ms", "render_read_ms")])
                digests.update(r["sha256"] for r in batch.metadata["rows"])
                free, total = torch.cuda.mem_get_info()
                memory.append((total - free) / 2**20)
                del batch
            if len(digests) != count:
                raise RuntimeError(f"Duplicate RGB hashes in {count} distinct test states")
            report["state_ms"], report["render_read_ms"] = np.mean(times, axis=0).tolist()
            report["state_p95_ms"] = float(np.percentile(times, 95, axis=0)[0])
            report["device_used_sampled_MiB"] = max(memory)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        sync()
        report.update(
            frames=count,
            seconds=elapsed,
            fps=count / elapsed,
            torch_peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            steady_steps={k: v - baseline[k] for k, v in steps.items()},
        )
        if any(report["steady_steps"].values()) or c.scene.t != t:
            raise RuntimeError("Physical step during collection")
        if args.check:
            report["validation"] = validate(c, out, args.stress, rank)
            diff = {k: v - baseline[k] for k, v in steps.items()}
            if diff != {"Simulator": 1, "Scene": 1, "ParallelStage1BaseEnv": 0}:
                raise RuntimeError(f"Unexpected validation steps {diff}")
            report["comparison_steps"] = diff


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs-per-gpu", dest="envs", type=int, default=32)
    parser.add_argument("--size", type=int, default=84)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument(
        "--probe", type=int, default=2, help="Images per rank for encoder/DDP backward, 0 disables"
    )
    parser.add_argument(
        "--check", action="store_true", help="Full geometric tests in a separate 2-env run"
    )
    parser.add_argument(
        "--stress", type=int, default=0, help="Extra even number of audited states per rank"
    )
    parser.add_argument(
        "--states", type=Path, help="Collect external NPZ instead of timing synthetic batches"
    )
    parser.add_argument("--out", type=Path, required=True, help="New shared run directory")
    parser.add_argument(
        "--dry-run", action="store_true", help="CPU routing, optional synthetic DDP, no Genesis"
    )
    args = parser.parse_args()
    if (
        min(args.envs, args.size, args.batches) < 1
        or min(args.seed, args.probe, args.stress) < 0
        or args.stress % 2
        or (args.stress and not args.check)
        or (args.check and (args.envs != 2 or args.states))
    ):
        parser.error(
            "Use positive sizes, --check with two environments, and even --stress with --check"
        )
    if not __debug__:
        parser.error("Checks require Python assertions")
    return args


def main():
    args = parse_args()
    env = os.environ
    rank = int(env.get("RANK", "0"))
    world = int(env.get("WORLD_SIZE", "1"))
    gpu = None if args.dry_run else bind_device(env)
    import numpy as np
    import torch
    import torch.distributed as dist

    if not args.dry_run:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError(f"Rank {rank} requires one visible CUDA GPU, selected {gpu}")
        torch.cuda.set_device(0)
    if world > 1:
        dist.init_process_group("gloo" if args.dry_run else "nccl", timeout=timedelta(minutes=45))

    def sync():
        if world > 1:
            dist.barrier()

    try:
        if rank == 0:
            args.out.mkdir(parents=True, exist_ok=False)
        sync()
        out = args.out / f"rank_{rank:04d}"
        out.mkdir()
        report = dict(
            rank=rank,
            local_rank=int(env.get("LOCAL_RANK", "0")),
            host=socket.gethostname(),
            world_size=world,
            gpu=gpu,
            egl=env.get("EGL_DEVICE_ID"),
            envs=args.envs,
            size=args.size,
            seed=args.seed + rank,
            torch=str(torch.__version__),
            mode="dry-run" if args.dry_run else "madrona",
        )
        if not args.dry_run:
            report.update(gpu_identity(torch))
        print("STAGE1_START", report, flush=True)
        (out / "startup.json").write_text(json.dumps(report, indent=2))
        if not args.dry_run:
            sync()
            if rank == 0:
                started = [
                    json.loads((args.out / f"rank_{i:04d}/startup.json").read_text())
                    for i in range(world)
                ]
                devices = [(w["host"], w["gpu_uuid"] or w["gpu"]) for w in started]
                if len(set(devices)) != world:
                    raise RuntimeError("GPU assigned to more than one worker")
            sync()
        source = load_states(args.states) if args.states else None
        if args.dry_run:
            if args.probe:
                fake = np.random.default_rng(args.seed + rank).integers(
                    0, 256, (min(args.envs, args.probe), 3, args.size, args.size), dtype=np.uint8
                )
                report["probe"] = image_probe(fake, torch.device("cpu"), world > 1)
            total = len(source[0]) if source else world * args.envs * args.batches
            report["planned_rows"] = sum(
                len(rows) for rows, _ in partitions(total, rank, world, args.envs)
            )
        else:
            run_gpu(args, rank, world, out, sync, report, source)
        (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        sync()
        if rank == 0:
            workers = [
                json.loads((args.out / f"rank_{i:04d}/metrics.json").read_text())
                for i in range(world)
            ]
            summary = dict(
                mode=report["mode"],
                world_size=world,
                envs_per_gpu=args.envs,
                size=args.size,
                global_envs=world * args.envs,
                workers=workers,
            )
            key = "planned_rows" if args.dry_run else "frames"
            summary[key] = sum(w[key] for w in workers)
            if source is not None and summary[key] != len(source[0]):
                raise RuntimeError("External source count mismatch")
            if not args.dry_run and len({w["probe_rgb_sha256"] for w in workers}) != world:
                raise RuntimeError("Identical previews for different rank seeds")
            if args.probe:
                norms = [w["probe"]["gradient_norm"] for w in workers]
                np.testing.assert_allclose(norms, norms[0], rtol=1e-5)
            if not args.dry_run:
                summary["global_fps"] = summary[key] / max(w["seconds"] for w in workers)
            (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
            print(
                "STAGE1_SUMMARY", {k: v for k, v in summary.items() if k != "workers"}, flush=True
            )
        sync()
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
