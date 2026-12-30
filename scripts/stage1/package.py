"""Build a portable Starlink/Franka test bundle, excluding caches and training runs."""
import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
FILES = (
    "src/stage1/**/*.py",
    "src/stage1/planning/README.md",
    "src/test/stage1/*.py",
    "src/test/stage1_pid_long_range_test.py",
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
    "src/tasks/RL_task_parallel_stage1.py",
    "src/tasks/RL_task_parallel_stage2.py",
    "src/RL/policies/*.py",
    "src/assets/registered_library/arms/starlink_sldasm9/kinematics.json",
    "src/assets/urdf/starlink_new/**/*",
    "src/assets/urdf/starlink_combine_starlink_space_manipulator_merged.SLDASM9/**/*",
    "src/assets/textures/earth_2k.png",
    "src/assets/textures/space_skybox_8k.png",
    "src/assets/meshes/env_sphere/**/*",
    "scripts/stage1/*.sh",
    "scripts/stage1/range_probe.py",
    "scripts/stage1/settling_report.py",
    "docs/stage1/README.md",
    "docs/stage1/fusion_geo.md",
    "docs/stage1/h1_b2_20261218.sha256",
    "docs/stage1/h1_b2_regression_20261218.md",
    "docs/stage1/h1_b2_paired32.png",
    "docs/stage1/h1_debug.md",
    "docs/stage1/h1_debug.png",
    "docs/stage1/capture/**/*",
)


def build(archive=ROOT / "artifacts/stage1/server.zip"):
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=4) as bundle:
        for pattern in FILES:
            files = sorted(p for p in ROOT.glob(pattern) if p.is_file())
            if not files:
                raise FileNotFoundError(pattern)
            for p in files:
                bundle.write(p, Path("stage1_server") / p.relative_to(ROOT))
    print(archive, sha256(archive.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/stage1/server.zip")
    build(parser.parse_args().out)
