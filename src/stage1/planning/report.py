"""Recompute tables and plots from the recorded physics, without importing Genesis."""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stage1.planning.evaluate import load_cases

colors = ["#156a91", "#cb602d", "#00836c"]
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "axes.labelcolor": "#27435a",
        "axes.titlecolor": "#123553",
        "axes.prop_cycle": plt.cycler(color=colors),
        "lines.linewidth": 1.1,
    }
)


def page(info, rows, data, i):
    fig, panel = plt.subplots(6, 2, figsize=(11.7, 15.2), sharex=True)
    fig.subplots_adjust(
        left=0.085, right=0.972, top=0.914, bottom=0.05, wspace=0.18, hspace=0.46
    )
    title = (
        f"{info['name']}     |     P / D    {info['P']} / {info['D']}     "
        f"Attitude P / D    {info['Pr']} / {info['Dr']}     |     "
        f"{'ARRIVED' if info['success'] else 'FAILED'}"
    )
    fig.text(0.07, 0.966, title, size=14, weight="bold", color="#173653")
    fig.text(
        0.07,
        0.944,
        f"Sample {info['sample']}    |    RMSE   {info['pos_rms_cm']:.2f} cm    "
        f"{info['att_rms_deg']:.2f} deg    |    Saturation   F {info['sat_force_pct']:.2f}%   "
        f"M {info['sat_torque_pct']:.2f}%    |    Strict envelope violations   {info['bad_s']:.2f} s",
    )
    t = rows.t_s
    for m, (key, title) in enumerate(
        [("p", "Root position (m)"), ("rpy_deg", "Root RPY (deg)")]
    ):
        ax = panel[0, m]
        ax.set_title(title + "  /  dashed reference", loc="left")
        for color, dim, label in zip(
            colors, "xyz", ("XYZ" if not m else ["roll", "pitch", "yaw"])
        ):
            ax.plot(t, rows[key + "_" + dim], color=color, label=label)
            ax.plot(t, rows["ref_" + key + "_" + dim], color="#182536", ls="--", lw=0.8)
        ax.legend(loc="best", ncol=3, fontsize=7)
    for ax, values, name in [
        (panel[1, 0], rows.pos_err_m * 100, "Position error (cm)"),
        (panel[1, 1], rows.att_err_deg, "Attitude error (deg)"),
    ]:
        ax.plot(t, values)
        ax.set_title(name, loc="left")
    for ax, key, name in [
        (panel[2, 0], "speed", "Linear speed (m/s)"),
        (panel[2, 1], "angular_speed", "Physical angular speed (rad/s)"),
    ]:
        ax.set_title(name, loc="left")
        ax.plot(t, rows[key], label="measured")
        ax.plot(t, rows["ref_" + key], ls="--", label="reference")
        ax.legend(fontsize=7)
    for m, title in enumerate(["Force (N)", "Torque (N m)"]):
        ax = panel[3, m]
        ax.set_title(title + "  /  applied, 3 ms", loc="left")
        section = slice(3 * m, 3 * m + 3)
        ax.plot(
            data["time"][1:], data["wrench"][:, i, section], lw=0.6, rasterized=True
        )
        ax.text(
            0.015,
            0.04,
            f"Peak before clipping   {abs(data['raw'][:,i,section]).max():.1f}",
            fontsize=7,
            transform=ax.transAxes,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
        )
        ax.legend("XYZ", ncol=3, fontsize=7)
    ax = panel[4, 0]
    ax.set_title("Saturated ticks per 30 ms window (%)", loc="left")
    ax.plot(t, rows.sat_force_pct, label="force")
    ax.plot(t, rows.sat_torque_pct, label="torque", ls="--")
    ax.set_ylim(
        -1, max(11, 1.1 * rows[["sat_force_pct", "sat_torque_pct"]].max().max())
    )
    ax.legend(fontsize=7)
    ax = panel[4, 1]
    ax.set_title("Signed axial distance (m) and lateral distance (m)", loc="left")
    ax.plot(t, rows.s, label="axial")
    ax.plot(t, rows.lateral, label="lateral")
    ax.plot(t, rows.lateral + rows.margin_cone, label="cone radius", ls="--")
    ax.legend(fontsize=7)
    ax = panel[5, 0]
    ax.set_title("Strict violations by channel", loc="left")
    keys = [k for k in rows if k.startswith("margin_")]
    for j, key in enumerate(keys):
        ax.fill_between(
            t, j - 0.39, j + 0.39, where=rows[key] < -1e-6, step="mid", color="#c44722"
        )
        ax.scatter(
            t[rows[key] < -1e-6],
            np.full(sum(rows[key] < -1e-6), j),
            s=1,
            color="#c44722",
        )
    ax.set_yticks(range(len(keys)), [k[7:] for k in keys], fontsize=7)
    ax.set_ylim(-0.6, len(keys) - 0.4)
    ax = panel[5, 1]
    ax.set_title("Terminal hold (30 ms samples)", loc="left")
    ax.plot(t, rows.hold)
    ax.axhline(34, color="#bb501f", ls="--", label="required = 34")
    ax.fill_between(
        t, 0, rows.hold, where=rows.success, color=colors[2], alpha=0.4, label="success"
    )
    ax.legend(fontsize=7)
    for ax in panel.flat:
        ax.grid(alpha=0.16)
        ax.set_xlim(0, 27)
        ax.set_xticks([0, 5, 10, 15, 20, 25, 27])
    for ax in panel[-1]:
        ax.set_xlabel("Time (s)")
    return fig


def comparison(out):
    """Compare frequency and gains on the same nominal B trajectory."""
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 6.6))
    fig.subplots_adjust(
        left=0.075, right=0.974, top=0.80, bottom=0.105, hspace=0.43, wspace=0.21
    )
    palette = ["#bd5123", "#325ca2", "#008068"]
    labels = ["H0   original gains", "H1   original gains", "H1   candidate gains"]
    for color, label, (group, i) in zip(
        palette, labels, [("baseline", 2), ("baseline", 3), ("tuning", 7)]
    ):
        f = pd.read_csv(out / "csv" / f"{group}_{i:02}_B_{'H0' if i==2 else 'H1'}.csv")
        axes[0, 0].plot(f.t_s, f.pos_err_m * 100, color=color, label=label, lw=1.8)
        axes[0, 1].plot(f.t_s, f.att_err_deg, color=color, lw=1.8)
        axes[1, 1].plot(f.t_s, f.s * 100, color=color, lw=1.8)
        with np.load(out / (group + ".npz")) as d:
            t = d["time"][1:]
            m = (t >= 9.99) & (t <= 10.11)
            axes[1, 0].plot(t[m], d["raw"][m, i, 0], color=color, ls=":", lw=1.3)
            axes[1, 0].plot(
                t[m], d["wrench"][m, i, 0], color=color, marker=".", ms=3, lw=1.2
            )
    axes[1, 0].set_yscale("symlog", linthresh=20)
    axes[1, 0].set_yticks([-8000, -250, 0, 250], ["−8000", "−250", "0", "250"])
    for y in [-250, 250]:
        axes[1, 0].axhline(y, c="#68747a", ls="--", lw=0.7)
    axes[1, 1].set(xlim=(23, 27), ylim=(-3, 16))
    axes[1, 1].axhspan(-3, 0, color="#ffe4db")
    axes[1, 1].axhline(0, color="#7e3e24", lw=0.9)
    titles = [
        "Position error (cm)",
        "Attitude error (deg)",
        "X force (N)  /  dotted before clipping, solid applied",
        "Distance to stop plane (cm)  /  negative is overshoot",
    ]
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, loc="left", weight="bold", fontsize=10.5)
        ax.grid(alpha=0.17)
        ax.set_xlabel("Time (s)")
    fig.text(
        0.07,
        0.93,
        "Stage 1    /    B trajectory at 10 m",
        weight="bold",
        fontsize=16,
        color="#153457",
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.065, 0.915),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    fig.savefig(out / "comparison.png", dpi=160)
    plt.close(fig)


def report(out):
    rows_dir = out / "csv"
    rows_dir.mkdir(exist_ok=True, parents=True)
    all_results = []
    for group in ("baseline", "sweep", "tuning", "random"):
        path = out / (group + ".npz")
        if not path.exists():
            continue
        with PdfPages(out / (group + ".pdf")) as pdf:
            for info, rows, data, i in load_cases(path):
                all_results.append(info)
                rows.to_csv(
                    rows_dir / (info["name"] + ".csv"), index=False, float_format="%.9g"
                )
                fig = page(info, rows, data, i)
                pdf.savefig(fig, dpi=140)
                plt.close(fig)
        print(group, "done", flush=True)
    if all((out / (g + ".npz")).exists() for g in ("baseline", "tuning")):
        comparison(out)
    frame = pd.DataFrame(all_results)
    frame.to_csv(out / "summary.csv", index=False, float_format="%.9g")
    frame.to_json(out / "summary.json", orient="records", indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/stage1_m0_m2"))
    report(parser.parse_args().out)
