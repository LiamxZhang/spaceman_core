"""Bundle the Stage 2 supervisor, runtime helpers and selected scene assets."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
PATTERNS = (
    "src/stage2/*.py",
    "src/test/stage2/*.py",
    "scripts/stage2/*.sh",
    "scripts/stage2/*.py",
    "src/stage1/__init__.py",
    "src/stage1/capture/__init__.py",
    "src/stage1/capture/server.py",
    "src/stage1/offline/__init__.py",
    "src/stage1/offline/model.py",
    "src/stage1/vision/__init__.py",
    "src/stage1/vision/runtime.py",
    "src/configs/**/*.py",
    "src/configs/**/*.yaml",
    "src/controllers/**/*.py",
    "src/robots/**/*.py",
    "src/envs/**/*.py",
    "src/sensors/**/*.py",
    "src/utils/**/*.py",
    "src/tasks/task.py",
    "src/tasks/RL_task.py",
    "src/tasks/RL_task_parallel.py",
    "src/tasks/RL_task_parallel_stage2.py",
    "src/RL/policies/*.py",
    "src/assets/registered_library/arms/starlink_sldasm9/kinematics.json",
    "src/assets/urdf/starlink_new/**/*",
    "src/assets/urdf/starlink_combine_starlink_space_manipulator_merged.SLDASM9/**/*",
    "src/assets/textures/earth_2k.png",
    "src/assets/textures/space_skybox_8k.png",
    "src/assets/meshes/env_sphere/**/*",
    "docs/stage2/supervised.md",
    "docs/stage2/tcp*.md",
    "docs/stage2/tcp*.png",
)


def build(out):
    out.parent.mkdir(parents=True, exist_ok=True)
    files = set()
    for pattern in PATTERNS:
        paths = [
            p
            for p in ROOT.glob(pattern)
            if p.is_file() and "__pycache__" not in p.parts
        ]
        if not paths:
            raise FileNotFoundError(pattern)
        files.update(paths)
    temporary = out.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=4) as archive:
        for path in sorted(files):
            archive.write(path, Path("stage2_supervised") / path.relative_to(ROOT))
    with ZipFile(temporary) as archive:
        broken = archive.testzip()
        if broken:
            raise ValueError(f"corrupt member: {broken}")
    temporary.replace(out)
    print(out, sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "artifacts/stage2/supervised_server.zip"
    )
    build(parser.parse_args().out)
