"""docs/figures/measurement_guide.png 생성 스크립트.

    python docs/figures/make_measurement_guide.py

그림 안 글자는 한글 글꼴이 없는 PC 에서도 깨지지 않게 치수 번호(D01~D22)와 짧은 영어만 쓴다.
번호의 뜻·재는 법은 docs/dimensions.md 표에 있다. 치수 값은 기본값(성인 검지 대략치)으로 그린다.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, Ellipse, FancyBboxPatch  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402

from fpd.config import FingerDimensions  # noqa: E402
from fpd.measurements import DIMENSIONS  # noqa: E402

KEY = "#2a78d6"  # A형 계산에 쓰는 치수
OTHER = "#52514e"  # 3D·B형용 치수
SKIN = "#f1e6dc"
EDGE = "#9c8f84"
INK = "#0b0b0b"
MUTED = "#8a8984"
SURFACE = "#fcfcfb"
NAIL = "#f8f1ec"

F = FingerDimensions()
A_TYPE = {d.code for d in DIMENSIONS if d.a_type}  # 보고서 ★ 와 같은 출처


def color(code):
    return KEY if code in A_TYPE else OTHER


def tag(ax, x, y, code, rot=0, ha="center", va="center"):
    ax.text(
        x, y, code, rotation=rot, ha=ha, va=va, fontsize=9, fontweight="bold", color=color(code),
        bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none"), zorder=10,
    )


def dim_h(ax, x0, x1, y, code, ext_from=None, text_dy=0.0):
    """가로 치수선 (x0 → x1, 높이 y). ext_from=(y0, y1) 이면 보조선."""
    c = color(code)
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="<->", color=c, lw=1.3, shrinkA=0, shrinkB=0))
    if ext_from is not None:
        for x, yy in zip((x0, x1), ext_from):
            ax.plot([x, x], [yy, y], color=c, lw=0.7, ls=":")
    tag(ax, (x0 + x1) / 2, y + text_dy, code)


def dim_v(ax, x, y0, y1, code, text_dx=0.0):
    c = color(code)
    ax.annotate("", xy=(x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="<->", color=c, lw=1.3, shrinkA=0, shrinkB=0))
    tag(ax, x + text_dx, (y0 + y1) / 2, code)


def joint_mark(ax, x, y=0.0):
    ax.plot(x, y, marker="o", ms=7, mfc=SURFACE, mec=INK, mew=1.2, zorder=8)
    ax.plot(x, y, marker="+", ms=7, color=INK, mew=1.0, zorder=9)


def profile(xs, hs, tip_round=True, cap=None):
    """두께 분포 h(x) 로 손가락 외곽(위·아래) 다각형을 만든다.

    끝은 반원(cap=None, 반지름 h/2) 또는 x 방향 반축이 cap 인 타원 마개.
    """
    xs, hs = np.asarray(xs, float), np.asarray(hs, float)
    f = PchipInterpolator(xs, hs)
    x = np.linspace(xs[0], xs[-1], 200)
    h = f(x)
    top = np.c_[x, h / 2]
    bot = np.c_[x[::-1], -h[::-1] / 2]
    pts = [top]
    if tip_round:
        r = h[-1] / 2
        rx = r if cap is None else cap
        a = np.linspace(np.pi / 2, -np.pi / 2, 40)
        pts.append(np.c_[x[-1] + rx * np.cos(a), r * np.sin(a)])
    pts.append(bot)
    return np.vstack(pts)


def setup(ax, title):
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.set_aspect("equal")
    ax.axis("off")


def panel_affected_side(ax):
    setup(ax, "(a) Affected finger - side view (A-type stump)")
    L1, Ls = F.proximal_length, F.stump_length
    xs = [-8, 0, L1 * 0.5, L1, L1 + 3, L1 + Ls - 2]
    hs = [F.mcp_height + 2, F.mcp_height, F.proximal_height, F.pip_height, F.stump_height, F.stump_tip_height]
    poly = profile(xs, hs, cap=2.0)  # 잔존부 끝 = D08 위치
    ax.fill(*poly.T, color=SKIN, ec=EDGE, lw=1.2)
    # 관절 중심 표시
    joint_mark(ax, 0)
    joint_mark(ax, L1)
    ax.text(0, -F.mcp_height / 2 - 6.5, "MCP centre", ha="center", fontsize=7.5, color=MUTED)
    ax.text(L1, -F.pip_height / 2 - 6.5, "PIP centre", ha="center", fontsize=7.5, color=MUTED)
    # 손바닥면 주름 (손가락 뿌리 주름, PIP 주름)
    crease0 = L1 - F.ring_zone_length
    for x in (crease0, L1):
        ax.plot([x, x], [-F.proximal_height / 2 - 0.2, -F.proximal_height / 2 + 2.2], color=EDGE, lw=1.6)
        ax.plot([x, x], [-F.mcp_height / 2 - 2.5, -F.proximal_height / 2], color=KEY, lw=0.7, ls=":")
    # 길이
    dim_h(ax, 0, L1, F.mcp_height / 2 + 6, "D01", ext_from=(0, 0))
    dim_h(ax, L1, L1 + Ls, F.mcp_height / 2 + 6, "D08", ext_from=(0, 0))
    dim_h(ax, crease0, L1, -F.mcp_height / 2 - 2.5, "D05", text_dy=-2.6)
    # 높이
    dim_v(ax, L1 * 0.5, -F.proximal_height / 2, F.proximal_height / 2, "D03", text_dx=0)
    dim_v(ax, L1, -F.pip_height / 2, F.pip_height / 2, "D07", text_dx=-4.6)
    dim_v(ax, L1 + 3, -F.stump_height / 2, F.stump_height / 2, "D10", text_dx=3.4)
    dim_v(ax, L1 + Ls - 2, -F.stump_tip_height / 2, F.stump_tip_height / 2, "D13", text_dx=6.0)
    ax.text(crease0 + F.ring_zone_length / 2, -F.mcp_height / 2 - 9.5, "palm side creases", ha="center", fontsize=7.5, color=MUTED)
    ax.set_xlim(-12, L1 + Ls + 10)
    ax.set_ylim(-24, 22)


def panel_affected_top(ax):
    setup(ax, "(b) Affected finger - back of hand view")
    L1, Ls = F.proximal_length, F.stump_length
    xs = [-8, 0, L1 * 0.5, L1, L1 + 3, L1 + Ls - 2]
    ws = [F.mcp_width + 3, F.mcp_width, F.proximal_width, F.pip_width, F.stump_width, F.stump_tip_width]
    poly = profile(xs, ws, cap=2.0)
    ax.fill(*poly.T, color=SKIN, ec=EDGE, lw=1.2)
    dim_v(ax, 0, -F.mcp_width / 2, F.mcp_width / 2, "D14", text_dx=-4.5)
    dim_v(ax, L1 * 0.5, -F.proximal_width / 2, F.proximal_width / 2, "D02")
    dim_v(ax, L1, -F.pip_width / 2, F.pip_width / 2, "D06", text_dx=-4.2)
    dim_v(ax, L1 + 3, -F.stump_width / 2, F.stump_width / 2, "D09", text_dx=3.6)
    dim_v(ax, L1 + Ls - 2, -F.stump_tip_width / 2, F.stump_tip_width / 2, "D12", text_dx=6.0)
    ax.text(L1 + 1.5, F.pip_width / 2 + 3, "3 mm", fontsize=7.5, color=MUTED, ha="center")
    ax.text(L1 + Ls - 2, -F.stump_tip_width / 2 - 4, "2 mm from end", fontsize=7.5, color=MUTED, ha="center")
    ax.text(0, F.mcp_width / 2 + 3, "(fist: knuckles)", fontsize=7.5, color=MUTED, ha="center")
    ax.set_xlim(-12, L1 + Ls + 10)
    ax.set_ylim(-20, 20)


def panel_contra_side(ax):
    setup(ax, "(c) Other hand, same finger - side view")
    L1, L2, L3 = F.contra_proximal_length, F.middle_length, F.distal_length
    nail_mid = L1 + L2 + L3 * 0.55
    xs = [-8, 0, L1 * 0.5, L1, L1 + L2 * 0.5, L1 + L2, nail_mid, L1 + L2 + L3 - F.tip_height / 2]
    hs = [F.mcp_height + 2, F.mcp_height, F.proximal_height, F.pip_height, (F.pip_height + F.dip_height) / 2 - 1.5,
          F.dip_height, F.tip_height, F.tip_height - 0.5]
    poly = profile(xs, hs)
    ax.fill(*poly.T, color=SKIN, ec=EDGE, lw=1.2)
    nail_x = np.linspace(L1 + L2 + 3, L1 + L2 + L3 - 4, 20)
    ax.plot(nail_x, np.full_like(nail_x, F.tip_height / 2 + 0.6), color=EDGE, lw=3, solid_capstyle="round")
    for x in (0, L1, L1 + L2):
        joint_mark(ax, x)
    y = F.mcp_height / 2 + 6
    dim_h(ax, 0, L1, y, "D16", ext_from=(0, 0))
    dim_h(ax, L1, L1 + L2, y, "D17", ext_from=(0, 0))
    dim_h(ax, L1 + L2, L1 + L2 + L3, y, "D18", ext_from=(0, 0))
    dim_v(ax, L1 + L2, -F.dip_height / 2, F.dip_height / 2, "D20", text_dx=-5.5)
    dim_v(ax, nail_mid, -F.tip_height / 2, F.tip_height / 2, "D22", text_dx=4.2)
    ax.text(L1 + L2 + L3, -F.tip_height / 2 - 5, "fingertip\n(incl. soft tissue)", fontsize=7.5, color=MUTED, ha="center")
    ax.set_xlim(-12, L1 + L2 + L3 + 10)
    ax.set_ylim(-22, 22)


def panel_contra_top(ax):
    setup(ax, "(d) Other hand - back of hand view")
    L1, L2, L3 = F.contra_proximal_length, F.middle_length, F.distal_length
    nail_mid = L1 + L2 + L3 * 0.55
    xs = [-8, 0, L1 * 0.5, L1, L1 + L2 * 0.5, L1 + L2, nail_mid, L1 + L2 + L3 - F.tip_width / 2]
    ws = [F.mcp_width + 3, F.mcp_width, F.proximal_width, F.pip_width, (F.pip_width + F.dip_width) / 2 - 1.5,
          F.dip_width, F.tip_width, F.tip_width - 1]
    poly = profile(xs, ws)
    ax.fill(*poly.T, color=SKIN, ec=EDGE, lw=1.2)
    nail = FancyBboxPatch((L1 + L2 + 3, -F.tip_width / 2 + 2.5), L3 - 6, F.tip_width - 5,
                          boxstyle="round,pad=0,rounding_size=3", fc=NAIL, ec=EDGE, lw=1)
    ax.add_patch(nail)
    dim_v(ax, L1 + L2, -F.dip_width / 2, F.dip_width / 2, "D19", text_dx=-4.0)
    dim_v(ax, nail_mid, -F.tip_width / 2, F.tip_width / 2, "D21", text_dx=5.0)
    ax.text(nail_mid, F.tip_width / 2 + 3, "middle of nail", fontsize=7.5, color=MUTED, ha="center")
    ax.set_xlim(-12, L1 + L2 + L3 + 10)
    ax.set_ylim(-20, 20)


def panel_section(ax):
    setup(ax, "(e) Cross-section: width, height, circumference")
    w, h = F.proximal_width, F.proximal_height
    ax.add_patch(Ellipse((0, 0), w, h, fc=SKIN, ec=EDGE, lw=1.2))
    dim_h(ax, -w / 2, w / 2, -h / 2 - 3, "D02", ext_from=(0, 0))
    dim_v(ax, w / 2 + 3, -h / 2, h / 2, "D03", text_dx=3.0)
    ax.text(0, h / 2 + 2.5, "back of hand", ha="center", fontsize=7.5, color=MUTED)
    ax.text(0, -h / 2 - 8.5, "palm", ha="center", fontsize=7.5, color=MUTED)
    # 종이띠 둘레 측정
    x0 = w / 2 + 14
    t = np.linspace(0, 2 * np.pi, 100)
    ax.plot(x0 + (w / 2 + 0.8) * np.cos(t) * 0.5, (h / 2 + 0.8) * np.sin(t) * 0.5 + 0, color=OTHER, lw=0)  # 자리 확보용
    strip_y = 0
    C = F.proximal_circumference / 2.2  # 그림 축척
    ax.add_patch(FancyBboxPatch((x0, strip_y - 1.2), C, 2.4, boxstyle="square,pad=0", fc="#fffbe6", ec=OTHER, lw=1))
    ax.plot([x0, x0], [strip_y - 3, strip_y + 3], color=OTHER, lw=1.2)
    ax.plot([x0 + C, x0 + C], [strip_y - 3, strip_y + 3], color=OTHER, lw=1.2)
    dim_h(ax, x0, x0 + C, strip_y + 6, "D04")
    ax.text(x0 + C / 2, strip_y - 6.5, "paper strip: wrap once, mark overlap,\nunroll, measure with caliper\n(same for D11 on the stump)",
            ha="center", va="top", fontsize=7.5, color=MUTED)
    ax.set_xlim(-w / 2 - 6, x0 + C + 4)
    ax.set_ylim(-22, 16)


def panel_joint_and_angles(ax):
    setup(ax, "(f) Joint centre mark and angles")
    # 관절 중심 표시법: 측면 주름 끝의 중간 높이
    h = F.pip_height
    xs = [-20, -10, 0, 10, 20]
    hs = [F.proximal_height, F.proximal_height, h, F.stump_height, F.stump_height]
    poly = profile(xs, hs, tip_round=False)
    ax.fill(*poly.T, color=SKIN, ec=EDGE, lw=1.2)
    for dx in (-1.2, 0, 1.2):
        ax.plot([dx, dx * 0.6], [h / 2 - 0.5, h / 2 - 4], color=EDGE, lw=1)
        ax.plot([dx, dx * 0.6], [-h / 2 + 0.5, -h / 2 + 4], color=EDGE, lw=1)
    joint_mark(ax, 0)
    ax.annotate("side skin creases:\nmark the middle\n(half height)", xy=(0, 0), xytext=(-21, -19), fontsize=7.5, color=MUTED,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    # 각도 정의
    ox, oy = 38, 4
    L = 16
    ang = np.radians(-50)
    ax.plot([ox - L, ox], [oy, oy], color=EDGE, lw=6, solid_capstyle="round")
    ax.plot([ox, ox + L * np.cos(ang)], [oy, oy + L * np.sin(ang)], color=EDGE, lw=6, solid_capstyle="round")
    ax.plot([ox, ox + L], [oy, oy], color=MUTED, lw=1, ls="--")
    ax.add_patch(Arc((ox, oy), 14, 14, theta1=-50, theta2=0, color=KEY, lw=1.6))
    ax.text(ox + 9.5, oy - 4.2, "flexion\nangle", fontsize=7.5, color=KEY)
    joint_mark(ax, ox, oy)
    ax.text(ox - L - 2, oy - 16, "straight = 0 deg, bending to palm = +\n"
            "goniometer on back of finger:\n- affected PIP: min / max active\n- other hand: (PIP, DIP) pairs x 5-7",
            fontsize=7.5, color=MUTED, va="top")
    ax.set_xlim(-24, 60)
    ax.set_ylim(-30, 16)


def main(out: Path) -> Path:
    fig, axs = plt.subplots(3, 2, figsize=(13, 11), dpi=150, gridspec_kw={"hspace": 0.12, "wspace": 0.04})
    fig.patch.set_facecolor(SURFACE)
    panel_affected_side(axs[0, 0])
    panel_affected_top(axs[0, 1])
    panel_contra_side(axs[1, 0])
    panel_contra_top(axs[1, 1])
    panel_section(axs[2, 0])
    panel_joint_and_angles(axs[2, 1])
    fig.suptitle("Finger measurement guide (D01-D22, mm)", fontsize=14, color=INK, x=0.02, ha="left", y=1.005)
    fig.text(0.02, 0.962, "blue = used in A-type kinematics now,  gray = 3D model / B-type.   "
             "Lengths are between joint centres (marked +). See docs/dimensions.md for the table.",
             fontsize=9, color=OTHER)
    fig.savefig(out, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(main(Path(__file__).with_name("measurement_guide.png")))
