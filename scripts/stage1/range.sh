#!/usr/bin/env bash
# Reproduce the d1000 comparison with the same split and global batch as fusion_1000.
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${1:-}" in
    backfill|train|test|geo-train|geo-probe|geo-test|ablations|sweep|report) action=$1 ;;
    *) echo "usage: R=/path/to/run X=/path/to/new/run bash scripts/stage1/range.sh {backfill|train|test|geo-train|geo-probe|geo-test|ablations|sweep|report}" >&2; exit 2 ;;
esac
data="${R:?set R to the run containing d1000}/d1000"
ranges="${X:?set X to a fresh experiment directory}/ranges"
vision=(bash scripts/stage1/vision.sh)
train_range_model() {
    local name=$1 mode=$2
    shift 2
    GPUS="${GPUS:-4}" "${vision[@]}" train --data "$data" --ranges "$ranges" \
        --mode "$mode" --kind b2 --out "$X/$name" --seed 42 --device "${DEVICE:-cuda}" \
        --epochs "${EPOCHS:-100}" --batch "${BATCH:-8}" --workers "${WORKERS:-2}" --lr 0.0003 "$@"
}
test_range_model() {
    local name=$1 model=$2
    shift 2
    GPUS=1 "${vision[@]}" evaluate --data "$data" --ranges "$ranges" \
        --checkpoint "$X/$model/best.pt" --out "$X/test_$name" --device "${DEVICE:-cuda}" "$@"
}
case "$action" in
    backfill)
        GPUS="${GPUS:-4}" "${vision[@]}" backfill --data "$data" --out "$ranges" \
            --envs-per-gpu "${ENVS:-4}" --range-fov "${FOV:-80}" --range-min "${MIN_M:-3}" --range-max "${MAX_M:-20}"
        ;;
    train) train_range_model fusion_range fusion_range --range-stride "${STRIDE:-1}" ;;
    geo-train) train_range_model fusion_geo fusion_geo --range-stride "${STRIDE:-1}" ;;
    geo-probe)
        "${PYTHON:-python}" scripts/stage1/range_probe.py --data "$data" --ranges "$ranges" \
            --checkpoint "$X/fusion_geo/best.pt" --device "${DEVICE:-cuda}"
        ;;
    geo-test) test_range_model fusion_geo fusion_geo ;;
    test)
        test_range_model fusion_range fusion_range
        if [[ -f "$R/fusion_1000/best.pt" ]]; then
            GPUS=1 "${vision[@]}" evaluate --data "$data" --checkpoint "$R/fusion_1000/best.pt" --out "$X/test_fusion" --device "${DEVICE:-cuda}"
        fi
        ;;
    ablations)
        train_range_model center fusion_range --center-only
        test_range_model center center
        train_range_model self_range self_range --range-stride "${STRIDE:-1}"
        test_range_model self_range self_range
        train_range_model ideal fusion_range --ideal-range --range-stride "${STRIDE:-1}"
        test_range_model ideal ideal
        ;;
    sweep)
        for std in 0 0.02 0.05 0.10 0.20 0.50; do
            test_range_model "std_$std" fusion_range --range-std "$std" --range-bias 0 --range-quantum 0 --range-dropout 0
        done
        test_range_model no_returns fusion_range --range-dropout 1
        ;;
    report)
        "${PYTHON:-python}" - "$X" <<'PY'
import json
from pathlib import Path
import sys

files = sorted(Path(sys.argv[1]).glob("test_*/summary.json"))
if not files:
    raise SystemExit("No completed offline tests under X")
print(f"{'experiment':<20} {'valid':>9}  mean_mm   p95_mm   axial_mm   lateral_mm   mrad   pose_pass   corridor   empty")
for file in files:
    s = json.loads(file.read_text())
    p = s.get("prediction", {})
    def field(key, stat="mean"):
        return p.get(key, {}).get(stat, float("nan"))
    name = file.parent.name[5:]
    count = f"{s['valid']}/{s['total']}"
    corridor = s.get("planned", {}).get("strict_corridor", {}).get("count", 0)
    empty = s.get("range_coverage", {}).get("empty_frames", "-")
    print(f"{name:<20} {count:>9}  {field('stop_mm'):7.2f}  {field('stop_mm','p95'):7.2f}  "
          f"{field('stop_axial_mm'):9.2f}  {field('stop_lateral_mm'):11.2f}  "
          f"{field('stop_mrad'):5.2f}  {p.get('stop_pose_band',{}).get('count',0):10}  {corridor:9}  {empty:>6}")
PY
        ;;
esac
