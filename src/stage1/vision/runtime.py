"""Single node torchrun helpers. Import this module before torch or Genesis."""

from contextlib import contextmanager
from datetime import timedelta
import json
import os

from stage1.capture.server import bind_device, gpu_identity


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


class Worker:
    def __init__(self, device, rank, world, out):
        self.device, self.rank, self.world, self.out = device, rank, world, out
        self.folder = out / f"rank_{rank:04d}"

    def sync(self):
        if self.world > 1:
            import torch.distributed as dist

            dist.barrier()

    def collector(self, envs, size):
        from stage1.capture.collector import Collector

        # Avoid concurrent first-use kernel compilation.
        for owner in range(self.world):
            if owner == self.rank:
                collector = Collector(envs, size, backend="madrona")
            self.sync()
        return collector


@contextmanager
def worker(out, device="cuda"):
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    if world != int(os.getenv("LOCAL_WORLD_SIZE", 1)):
        raise ValueError("only single-node torchrun is supported")
    if device == "cuda":
        gpu = bind_device(os.environ)
    import torch
    import torch.distributed as dist

    if device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("expected one visible CUDA GPU per worker")
        torch.cuda.set_device(0)
        info = dict(gpu=gpu, **gpu_identity(torch))
    else:
        info = {}
    w = Worker(torch.device("cuda:0" if device == "cuda" else "cpu"), rank, world, out)
    if world > 1:
        dist.init_process_group(
            "nccl" if device == "cuda" else "gloo", timeout=timedelta(hours=2)
        )
    try:
        if rank == 0:
            out.mkdir(parents=True, exist_ok=False)
        w.sync()
        w.folder.mkdir()
        write_json(
            w.folder / "worker.json",
            dict(rank=rank, world=world, torch=str(torch.__version__), **info),
        )
        w.sync()
        if device == "cuda" and rank == 0:
            cards = [json.loads(p.read_text()) for p in out.glob("rank_*/worker.json")]
            if len({c["gpu_uuid"] or c["gpu"] for c in cards}) != world:
                raise RuntimeError("duplicate device assignment")
        w.sync()
        yield w
        w.sync()
    finally:
        if world > 1:
            dist.destroy_process_group()
