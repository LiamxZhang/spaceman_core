"""Store calibrated, noise-free sparse returns separately from trajectory labels."""

from dataclasses import asdict
from hashlib import sha256
import json
import numpy as np

from .ranging import Beams, calibration, scan, beam_pixels
from .runtime import write_json

VERSION = "stage1-sparse-range-v1"


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_scan(batch, folder, number, rows, beams):
    camera = calibration(batch.metadata)
    diagnostics = {}
    clean = scan(batch.truth.pop("depth"), camera, beams, diagnostics=diagnostics)
    if len(clean) != len(rows):
        raise ValueError("depth and sample batch lengths differ")
    np.savez_compressed(
        folder / f"scan_{number:06d}.npz",
        source=rows,
        sample_id=batch.sample_id,
        camera=json.dumps(camera),
        range_m=clean,
        **diagnostics,
    )


def validate(ids, expected, clean, beams):
    if not np.array_equal(ids, expected) or len(np.unique(ids)) != len(ids):
        raise ValueError("range sample_id mismatch")
    if (
        clean.shape != (len(ids), beams.grid, beams.grid)
        or clean.dtype != np.float32
        or not np.all((clean == 0) | ((clean >= beams.min_m) & (clean <= beams.max_m)))
    ):
        raise ValueError("invalid sparse range array")


def coverage(clean, visible_pixels, near_rejected):
    hit = clean > 0
    count = hit.sum(axis=(1, 2))
    c = hit.shape[1] // 2
    return dict(
        frames=len(clean),
        empty_frames=int((count == 0).sum()),
        frame_hit_rate=float((count > 0).mean()),
        frames_ge_3_hits=int((count >= 3).sum()),
        median_hits=float(np.median(count)),
        mean_near_rejected=float(near_rejected.mean()),
        no_visible_frames=int((visible_pixels == 0).sum()),
        grid_miss_frames=int(((count == 0) & (visible_pixels > 0)).sum()),
        mean_hits=float(count.mean()),
        beam_hit_rate=float(hit.mean()),
        center_hit_rate=float(hit[:, c, c].mean()) if hit.shape[1] % 2 else None,
        mean_hit_m=float(clean[hit].mean()) if hit.any() else None,
    )


def grid_comparison(clean):
    """Subsample a common field of view, retaining both edges and the centre."""
    intervals = clean.shape[1] - 1
    comparison = {}
    for stride in (1, 2, 4):
        if intervals % (2 * stride) or (stride > 1 and intervals < 8 * stride):
            continue
        subset = clean[:, ::stride, ::stride]
        count = (subset > 0).sum(axis=(1, 2))
        comparison[str(subset.shape[1])] = dict(
            frames=len(count),
            frame_hit_rate=float((count > 0).mean()),
            empty_frames=int((count == 0).sum()),
            mean_hits=float(count.mean()),
            frames_ge_3_hits=int((count >= 3).sum()),
        )
    return comparison


def preview(root, out, clean, camera, beams):
    """Overlay returns on the archived RGB for a quick self-occlusion check."""
    from PIL import Image, ImageDraw

    u, v, _ = beam_pixels(camera, beams)
    with np.load(root / "index.npz", allow_pickle=False) as z:
        rows = np.flatnonzero(z["split"] == "train")
        # Include sparse and dense frames. Keep the test split out of previews.
        order = rows[np.argsort((clean[rows] > 0).sum((1, 2)))]
        chosen = order[np.linspace(0, len(order) - 1, min(6, len(rows)), dtype=int)]
        shards, slots, ids, hashes = (
            z[k][chosen] for k in ("shard", "slot", "sample_id", "sha256")
        )
    size = 420
    canvas = Image.new(
        "RGB",
        (size * min(3, len(chosen)), (size + 28) * ((len(chosen) + 2) // 3) + 32),
        "#101924",
    )
    draw = ImageDraw.Draw(canvas)
    dense = beams.grid > 33
    legend = "misses hidden" if dense else "white ring = no return"
    draw.text(
        (12, 10),
        f"First surface   |   orange < 3 m    cyan 3-12 m    violet > 12 m    {legend}    |    grid {beams.grid} x {beams.grid}    |    {beams.min_m:g}-{beams.max_m:g} m",
    )
    for j, i in enumerate(chosen):
        rgb = np.load(root / shards[j] / "rgb.npy", mmap_mode="r", allow_pickle=False)[
            slots[j]
        ]
        if sha256(rgb.tobytes()).hexdigest() != hashes[j]:
            raise ValueError(f"RGB mismatch for {ids[j]}")
        x0, y0 = j % 3 * size, j // 3 * (size + 28) + 32
        canvas.paste(
            Image.fromarray(rgb.transpose(1, 2, 0)).resize((size, size)), (x0, y0)
        )
        pixels = zip(*np.nonzero(clean[i])) if dense else np.ndindex(clean[i].shape)
        for a, b in pixels:
            x = x0 + int((u[b] + 0.5) * size / rgb.shape[2])
            y = y0 + int((v[a] + 0.5) * size / rgb.shape[1])
            d = clean[i, a, b]
            color = "#ffa525" if d < 3 else "#00e3ff" if d <= 12 else "#cb8cff"
            if dense:
                draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=color)
            elif d:
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color, outline="black")
            else:
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), outline="white")
        draw.text(
            (x0 + 10, y0 + size + 7), f"{ids[j]}   |   {(clean[i] > 0).sum()} returns"
        )
    canvas.save(out / "range_preview.png")


def merge_ranges(root, out, beams):
    with np.load(root / "index.npz", allow_pickle=False) as index:
        ids, split = index["sample_id"], index["split"]
    clean = np.empty((len(ids), beams.grid, beams.grid), np.float32)
    visible = np.empty(len(ids), dtype=np.int64)
    rejected = np.empty_like(visible)
    seen = np.zeros(len(ids), bool)
    camera = None
    for part in sorted(out.glob("rank_*/scan_*.npz")):
        with np.load(part, allow_pickle=False) as z:
            rows, values = z["source"], z["range_m"]
            if (
                np.any(rows < 0)
                or np.any(rows >= len(ids))
                or seen[rows].any()
                or len(np.unique(rows)) != len(rows)
            ):
                raise ValueError("invalid or repeated range rows")
            validate(z["sample_id"], ids[rows], values, beams)
            current = json.loads(z["camera"].item())
            if camera is not None and current != camera:
                raise ValueError("camera changed between range shards")
            camera = current
            seen[rows] = True
            clean[rows] = values
            visible[rows] = z["visible_pixels"]
            rejected[rows] = z["near_rejected"]
    if not seen.all():
        raise ValueError("incomplete range collection")
    validate(ids, ids, clean, beams)
    preview(root, out, clean, camera, beams)
    np.savez_compressed(out / "ranges.npz", sample_id=ids, range_m=clean)
    summary = dict(
        version=VERSION,
        beams=asdict(beams),
        camera=camera,
        index_sha256=digest(root / "index.npz"),
        ranges_sha256=digest(out / "ranges.npz"),
        coverage=coverage(clean, visible, rejected),
        splits={
            k: coverage(clean[split == k], visible[split == k], rejected[split == k])
            for k in ("train", "val", "test")
        },
        train_grids=grid_comparison(clean[split == "train"]),
    )
    write_json(out / "ranges.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def read_ranges(root, folder, ids, size):
    meta = json.loads((folder / "ranges.json").read_text())
    if (
        meta["version"] != VERSION
        or meta["camera"]["image_shape"] != [3, size, size]
        or meta["index_sha256"] != digest(root / "index.npz")
        or meta["ranges_sha256"] != digest(folder / "ranges.npz")
    ):
        raise ValueError("range files do not match dataset or checksum")
    with np.load(folder / "ranges.npz", allow_pickle=False) as z:
        clean = z["range_m"]
        validate(z["sample_id"], ids, clean, Beams(**meta["beams"]))
    return clean, {k: meta[k] for k in ("beams", "camera")}
