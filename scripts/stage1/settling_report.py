"""Read the final hold metrics from a completed Stage 1 closed-loop run."""

import argparse
import json
from pathlib import Path


def report(folder):
    summary = json.loads((folder / "summary.json").read_text())
    if "settling_config" not in summary:
        raise SystemExit("缺少停稳记录，请使用新版 evaluate --closed-loop 重新评估。")
    n = summary["total"]
    print(f"闭环样本 {n}，有效 {summary['valid']}，无效 {summary['invalid']}")
    if not summary["valid"]:
        raise SystemExit("没有可评估的轨迹。")
    cfg = summary["settling_config"]
    seconds = cfg["periods"] * cfg["ticks_per_period"] * cfg["physics_dt_s"]
    s = summary["settling"]
    print(f"最后 {seconds:.2f} s，连续 {cfg['periods']} 个任务周期")
    for label, item in (
        ("总线速度达标", s["linear_pass"]),
        ("轴向速度达标", s["axial_pass"]),
        ("横向速度达标", s["lateral_pass"]),
        ("角速度达标", s["angular_pass"]),
        ("四项速度同时达标", s["speed_pass"]),
        ("末段每 3 ms 物理速度均达标", s["physics_speed_pass"]),
        ("参考已进入完整保持期", s["reference_hold_complete"]),
        ("在网络终点附近停稳", s["settled"]),
        ("已停稳但未通过原到站判据", s["settled_not_arrived"]),
        ("原到站条件仅位置类未达标", s["position_only_miss"]),
        ("真实目标总位置达标", s["goal_position_pass"]),
        ("真实目标轴向达标", s["goal_axial_pass"]),
        ("真实目标横向达标", s["goal_lateral_pass"]),
        ("真实目标姿态达标", s["goal_attitude_pass"]),
        ("原任务最终稳定到站", summary["task"]["final_success"]),
        ("实际严格走廊达标", summary["measured"]["strict_corridor"]),
    ):
        print(f"{label}  {item['count']}/{n} ({item['rate_all']:.2%})")
    print("\n有效样本统计                         均值       P95      最大")
    for label, key in (
        ("最终线速度 mm/s", "final_linear_mm_s"),
        ("最终轴速 mm/s", "final_axial_mm_s"),
        ("最终横速 mm/s", "final_lateral_mm_s"),
        ("最终角速 mrad/s", "final_angular_mrad_s"),
        ("窗口峰值线速 mm/s", "max_linear_mm_s"),
        ("窗口峰值轴速 mm/s", "max_axial_mm_s"),
        ("窗口峰值横速 mm/s", "max_lateral_mm_s"),
        ("窗口峰值角速 mrad/s", "max_angular_mrad_s"),
        ("物理峰值线速 mm/s", "physics_max_linear_mm_s"),
        ("物理峰值角速 mrad/s", "physics_max_angular_mrad_s"),
        ("最大位置漂移 mm", "drift_mm"),
        ("最大姿态漂移 mrad", "drift_mrad"),
    ):
        m = s[key]
        print(f"{label:<21} {m['mean']:9.4f} {m['p95']:9.4f} {m['max']:9.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
