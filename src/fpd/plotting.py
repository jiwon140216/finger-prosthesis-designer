"""그래프·애니메이션 (Matplotlib). 화면 없이 파일로만 저장한다 (Agg 백엔드).

matplotlib 은 이 모듈 안에서만 import 한다: 계산만 쓰는 경우(테스트, 이후 GUI 의 계산 스레드)에
불필요하게 무거운 import 를 하지 않기 위함.
그래프 글자는 한글 글꼴이 없는 PC 에서도 깨지지 않도록 영어로 쓴다 (보고서 본문은 한국어).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import ATypeConfig
from .geometry import rotate
from .kinematics.type_a import ATypeEvaluation, capsule_radii, tip_position_P
from .optimize.type_a import Candidate

# 범주형 색 (dataviz 기본 팔레트 1~3번, 고정 순서) — 1안·2안·3안
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
FINGER_FILL = "#ecebe7"
FINGER_EDGE = "#b5b3ab"

MODE_EN = {"균형": "balanced", "정확도 우선": "accuracy-first", "공차 강건 우선": "robust-first"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
            "font.family": "DejaVu Sans",
        }
    )
    return plt


def _label(c: Candidate) -> str:
    return f"Design {c.rank} ({MODE_EN.get(c.mode, c.mode)}, {c.family})"


def plot_summary(cfg: ATypeConfig, cands: list[Candidate], path: Path) -> Path:
    """2×2: DIP-PIP 곡선 / DIP 오차 / 전달각 / 손끝 궤적."""
    plt = _plt()
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.2), dpi=130)
    tol = cfg.target.tolerance_deg
    lim = cfg.design

    ax = axs[0, 0]
    if cands:
        ev0 = cands[0].evaluation
        pip = ev0.motion.pip_deg
        ax.plot(pip, ev0.target_dip_deg, color=INK, lw=1.5, ls="--", label="target")
        ax.fill_between(pip, ev0.target_dip_deg - tol, ev0.target_dip_deg + tol, color=GRID, lw=0, label=f"±{tol:g}° band")
    for i, c in enumerate(cands):
        ax.plot(c.evaluation.motion.pip_deg, c.evaluation.motion.dip_deg, color=SERIES[i % 3], label=_label(c))
    ax.set(title="DIP vs PIP", xlabel="PIP flexion [deg]", ylabel="DIP flexion [deg]")
    ax.legend(loc="upper left")

    ax = axs[0, 1]
    ax.axhspan(-tol, tol, color=GRID, lw=0)
    ax.axhline(0, color=MUTED, lw=0.8)
    for i, c in enumerate(cands):
        ax.plot(c.evaluation.motion.pip_deg, c.evaluation.error_deg, color=SERIES[i % 3], label=f"Design {c.rank}")
    ax.set(title=f"DIP error (design − target), tolerance ±{tol:g}°", xlabel="PIP flexion [deg]", ylabel="error [deg]")
    ax.legend(loc="best")

    ax = axs[1, 0]
    ax.axhspan(0, lim.min_transmission_deg, color="#f6e3dc", lw=0)
    ax.axhline(lim.min_transmission_deg, color=MUTED, lw=1, ls="--")
    ax.text(0.01, lim.min_transmission_deg + 1, f"min {lim.min_transmission_deg:g}°", transform=ax.get_yaxis_transform(), color=INK_2, fontsize=8)
    for i, c in enumerate(cands):
        ax.plot(c.evaluation.motion.pip_deg, c.evaluation.motion.transmission_deg, color=SERIES[i % 3], label=f"Design {c.rank}")
    ax.set(title="Transmission angle min(μ, 180°−μ)", xlabel="PIP flexion [deg]", ylabel="[deg]", ylim=(0, 92))
    ax.legend(loc="lower left")

    ax = axs[1, 1]
    _draw_proximal(ax, cfg)
    if cands:
        ev0 = cands[0].evaluation
        tgt = tip_position_P(cfg.finger, ev0.design.dip_pivot, ev0.motion.pip_deg, ev0.target_dip_deg)
        ax.plot(tgt[:, 0], tgt[:, 1], color=INK, lw=1.5, ls="--", label="target tip path")
    for i, c in enumerate(cands):
        t = c.evaluation.motion.tip_P
        ax.plot(t[:, 0], t[:, 1], color=SERIES[i % 3], label=f"Design {c.rank}")
    ax.set(title="Fingertip trajectory (proximal phalanx fixed)", xlabel="x [mm] (distal +)", ylabel="y [mm] (dorsal +)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="lower left")

    fig.tight_layout()
    path = Path(path)
    fig.savefig(path)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 링크 그림
# ---------------------------------------------------------------------------
def _capsule(p, q, r, n=24) -> np.ndarray:
    p, q = np.asarray(p, float), np.asarray(q, float)
    ang = np.arctan2(*(q - p)[::-1])
    a1 = np.linspace(ang + np.pi / 2, ang + 3 * np.pi / 2, n)
    a2 = np.linspace(ang - np.pi / 2, ang + np.pi / 2, n)
    pts = np.vstack([p + r * np.c_[np.cos(a1), np.sin(a1)], q + r * np.c_[np.cos(a2), np.sin(a2)]])
    return pts


def _pose_geometry(cfg: ATypeConfig, ev: ATypeEvaluation, i: int) -> dict:
    f = cfg.finger
    m = ev.motion
    pip = np.radians(m.pip_deg[i])
    return {
        "mcp": np.array([-f.proximal_length, 0.0]),
        "o2": np.zeros(2),
        "o4": m.dip_pivot_P[i],
        "stump_end": rotate(np.array([f.stump_length, 0.0]), -pip),
        "tip": m.tip_P[i],
        "a": m.crank_pin_P[i],
        "b": m.rocker_pin_P[i],
    }


def _draw_proximal(ax, cfg: ATypeConfig):
    r_body, _, _ = capsule_radii(cfg, with_shell=False)
    r_env, _, _ = capsule_radii(cfg, with_shell=True)
    p, q = [-cfg.finger.proximal_length, 0], [0, 0]
    ax.fill(*_capsule(p, q, r_body).T, color=FINGER_FILL, ec=FINGER_EDGE, lw=1, alpha=0.5, zorder=0)
    ax.plot(*_capsule(p, q, r_env).T, color=FINGER_EDGE, lw=0.8, ls="--", zorder=0)
    ax.plot([0], [0], "o", color=INK_2, ms=4, zorder=1)


def draw_pose(ax, cfg: ATypeConfig, ev: ATypeEvaluation, i: int, color: str, ghost: bool = False):
    """한 자세의 손가락(캡슐, 채움)·외곽 검사 경계(점선)와 링크를 그린다.

    캡슐 반지름은 제약 검사(kinematics.type_a.capsule_radii)와 같은 값을 쓴다.
    채움 = 손가락/의수 몸체(높이/2), 점선 = 링크가 넘으면 안 되는 외곽(+ 껍데기 두께).
    """
    g = _pose_geometry(cfg, ev, i)
    a_fill = 0.25 if ghost else 1.0
    a_line = 0.35 if ghost else 1.0
    body = capsule_radii(cfg, with_shell=False)
    env = capsule_radii(cfg, with_shell=True)
    segs = [(g["mcp"], g["o2"]), (g["o2"], g["o4"]), (g["o4"], g["tip"])]
    for (p, q), rb, re in zip(segs, body, env):
        ax.fill(*_capsule(p, q, rb).T, color=FINGER_FILL, ec=FINGER_EDGE, lw=1, alpha=a_fill, zorder=0)
        if not ghost:
            ax.plot(*_capsule(p, q, re).T, color=FINGER_EDGE, lw=0.8, ls="--", zorder=0)
    if not ghost:
        ax.plot(*np.c_[g["o2"], g["stump_end"]], color=FINGER_EDGE, lw=1, ls=":", zorder=1)
    ax.plot(*np.c_[g["o2"], g["a"]], color=INK_2, lw=2.5, alpha=a_line, solid_capstyle="round", zorder=2)
    ax.plot(*np.c_[g["o4"], g["b"]], color=INK_2, lw=2.5, alpha=a_line, solid_capstyle="round", zorder=2)
    ax.plot(*np.c_[g["a"], g["b"]], color=color, lw=2.5, alpha=a_line, solid_capstyle="round", zorder=3)
    for key in ("o2", "o4"):
        ax.plot(*g[key], "o", ms=7, mfc=SURFACE, mec=INK, mew=1.5, alpha=a_line, zorder=4)
    for key in ("a", "b"):
        ax.plot(*g[key], "o", ms=6, mfc=color, mec=SURFACE, mew=1.5, alpha=a_line, zorder=4)
    return g


def _frame_limits(cfg: ATypeConfig, ev: ATypeEvaluation):
    f = cfg.finger
    r = max(f.proximal_height, f.middle_height, f.dip_height) / 2 + 3
    tips = ev.motion.tip_P
    xs = np.r_[-f.proximal_length * 0.6, tips[:, 0], ev.motion.dip_pivot_P[:, 0]]
    ys = np.r_[tips[:, 1], ev.motion.dip_pivot_P[:, 1], 0]
    return (xs.min() - r, xs.max() + r), (ys.min() - r, ys.max() + r)


def plot_linkage_poses(cfg: ATypeConfig, cand: Candidate, path: Path, n_poses: int = 5) -> Path:
    plt = _plt()
    ev = cand.evaluation
    color = SERIES[(cand.rank - 1) % 3]
    fig, ax = plt.subplots(figsize=(7, 6), dpi=130)
    idx = np.linspace(0, len(ev.motion.pip_deg) - 1, n_poses).round().astype(int)
    for k, i in enumerate(idx):
        draw_pose(ax, cfg, ev, i, color, ghost=(k != len(idx) - 1 and k != 0))
    ax.plot(ev.motion.tip_P[:, 0], ev.motion.tip_P[:, 1], color=color, lw=1.2, ls="--")
    for i in (idx[0], idx[-1]):
        g = _pose_geometry(cfg, ev, i)
        ax.annotate(
            f"PIP {ev.motion.pip_deg[i]:.0f}° / DIP {(round(float(ev.motion.dip_deg[i]), 1) or 0.0):.1f}°",
            g["tip"],
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
            color=INK_2,
        )
    d = cand.design
    ax.set_title(
        f"Design {cand.rank} linkage  (a={d.a:.1f}, b={d.b:.1f}, c={d.c:.1f}, d={d.d:.1f} mm)",
    )
    ax.set(xlabel="x [mm] (distal +)", ylabel="y [mm] (dorsal +)")
    xl, yl = _frame_limits(cfg, ev)
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_aspect("equal")
    fig.tight_layout()
    path = Path(path)
    fig.savefig(path)
    plt.close(fig)
    return path


def animate_linkage(cfg: ATypeConfig, cand: Candidate, path: Path, n_frames: int = 40, fps: int = 15) -> Path:
    """PIP 를 폈다 굽혔다 하는 GIF (Pillow 사용, 추가 설치 불필요)."""
    plt = _plt()
    from matplotlib.animation import FuncAnimation, PillowWriter

    ev = cand.evaluation
    color = SERIES[(cand.rank - 1) % 3]
    n = len(ev.motion.pip_deg)
    forward = np.linspace(0, n - 1, n_frames).round().astype(int)
    frames = np.r_[forward, forward[::-1]]
    fig, ax = plt.subplots(figsize=(6, 5.2), dpi=90)
    xl, yl = _frame_limits(cfg, ev)

    def draw(i):
        ax.clear()
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.set_aspect("equal")
        ax.grid(True, color=GRID)
        ax.plot(ev.motion.tip_P[:, 0], ev.motion.tip_P[:, 1], color=color, lw=1, ls="--", alpha=0.6)
        draw_pose(ax, cfg, ev, i, color)
        ax.set_title(
            f"Design {cand.rank}: PIP {ev.motion.pip_deg[i]:5.1f}°  DIP {ev.motion.dip_deg[i]:5.1f}° "
            f"(target {ev.target_dip_deg[i]:5.1f}°)",
            fontsize=10,
        )
        ax.set(xlabel="x [mm]", ylabel="y [mm]")

    anim = FuncAnimation(fig, draw, frames=frames, interval=1000 / fps)
    path = Path(path)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path
