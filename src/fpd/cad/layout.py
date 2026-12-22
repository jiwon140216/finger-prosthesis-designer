"""3D 모델·정역학이 함께 쓰는 부품 배치 치수 (CadQuery 없이 숫자만)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import ATypeConfig
from ..kinematics.type_a import ATypeDesign, simulate


def distal_body_start_mm(cfg: ATypeConfig) -> float:
    """끝마디 몸통·귀 연결부가 시작하는 D 프레임 x (DIP 힌지 보스 바로 앞)."""
    return cfg.parts.boss_radius_mm + 1.0


@dataclass(frozen=True)
class Layout:
    z1: float  # 1층 안쪽 면
    z1o: float
    z2: float
    z2o: float
    z3: float
    z3o: float  # 커플러 바깥 면
    z_head: float  # A·B 핀 머리 안쪽 면
    z_max: float  # 핀 머리까지 포함한 전체 반폭
    r_pin: float
    r_run: float  # 핀이 도는 구멍
    r_press: float  # 핀을 박는 구멍
    r_head: float
    r_boss: float
    ring_x: tuple[float, float]
    ring_inner: tuple[float, float]  # (반높이 a, 반폭 b)
    socket_start: float
    socket_end: float  # 소켓 바깥 끝 x
    nose_radius: float  # R_n
    joint_gap: float
    dip_miter_deg: float  # β_DIP
    pip_miter_deg: float  # β_PIP (소켓 손바닥 쪽)
    distal_start: float
    socket_outer: tuple[tuple[float, float], tuple[float, float]]  # (시작 (a, b), 끝 (a, b))
    plate_half_height: float  # 1층 옆판이 소켓 옆에 붙는 부분의 반높이

    @property
    def total_width(self) -> float:
        return 2.0 * self.z_max

    def socket_plate_root_depth(self) -> float:
        """1층 옆판이 소켓 몸통에서 떨어져 나가는 곳(소켓 끝)의 판 높이 [mm]."""
        return 2.0 * self.plate_half_height


def layout(design: ATypeDesign, cfg: ATypeConfig) -> Layout:
    f, p = cfg.finger, cfg.parts
    fit, wall, g = p.fit_clearance_mm, p.shell_wall_mm, p.layer_gap_mm
    socket_half_w = f.stump_width / 2 + fit + wall
    distal_half_w = max(f.dip_width, f.tip_width) / 2
    z1 = max(socket_half_w, f.pip_width / 2 + fit, distal_half_w + g)
    z1o = z1 + p.plate_thickness_mm
    z2 = z1o + g
    z2o = z2 + p.plate_thickness_mm
    z3 = z2o + g
    z3o = z3 + p.link_thickness_mm

    x_r1 = -(f.pip_height / 2 + 0.5)
    x_r0 = max(-f.ring_zone_length + 1.0, x_r1 - 14.0)
    if x_r1 - x_r0 < 5.0:
        x_r0 = x_r1 - 5.0
    ring_inner = (f.proximal_height / 2 + fit, f.proximal_width / 2 + fit)

    pip = np.linspace(cfg.motion.pip_min_deg, cfg.motion.pip_max_deg, 101)
    m = simulate(design, f, pip)
    dip_max = float(np.nanmax(m.dip_deg)) if np.any(m.valid) else cfg.design.dip_max_deg
    beta_dip = min(max(dip_max + 8.0, 20.0) / 2.0, 60.0)
    # 근위 링 손바닥쪽 앞 모서리가 PIP 수직선 뒤로 이미 차지하는 각
    ring_back = np.degrees(np.arctan2(-x_r1, ring_inner[0] + wall))
    beta_pip = float(np.clip(cfg.motion.pip_max_deg + 8.0 - ring_back, 10.0, 75.0))
    return Layout(
        z1=z1,
        z1o=z1o,
        z2=z2,
        z2o=z2o,
        z3=z3,
        z3o=z3o,
        z_head=z3o + g,
        z_max=z3o + g + p.pin_head_height_mm,
        r_run=p.running_hole_mm / 2,
        r_press=p.press_hole_mm / 2,
        r_head=p.pin_diameter_mm / 2 + p.pin_head_margin_mm,
        r_pin=p.pin_diameter_mm / 2,
        r_boss=p.boss_radius_mm,
        ring_x=(x_r0, x_r1),
        ring_inner=ring_inner,
        socket_start=1.5,
        socket_end=f.stump_length + fit + wall,
        nose_radius=f.dip_height / 2,
        joint_gap=0.5,
        dip_miter_deg=beta_dip,
        pip_miter_deg=beta_pip,
        distal_start=distal_body_start_mm(cfg),
        socket_outer=(
            (f.stump_height / 2 + fit + wall, f.stump_width / 2 + fit + wall),
            (f.stump_tip_height / 2 + fit + wall, f.stump_tip_width / 2 + fit + wall),
        ),
        plate_half_height=0.85 * min(f.stump_height, f.stump_tip_height) / 2 + 0.85 * (fit + wall),
    )
