"""A형 (PIP 구동) 손가락 의수의 운동학.

대상: 손끝~중간마디 절단, PIP 관절이 남은 경우. 남은 PIP 굽힘을 4절 링크로 의수 DIP 굽힘으로 바꾼다.

좌표계 (측면에서 본 시상면 2D, 길이 mm)
---------------------------------------
P 프레임 (근위): 원점 = PIP 관절 중심, +x = 근위지골 축 방향(손끝 쪽), +y = 손등(dorsal).
                 근위지골과 그 위의 근위 링이 고정된 '세계 좌표'. 그래프는 이 프레임으로 그린다.
M 프레임 (중간): 원점 = PIP 중심, +x = PIP→DIP. 의수 중간 소켓(잔존 중간마디에 끼움)에 고정.
D 프레임 (원위): 원점 = DIP 힌지 중심, +x = 손끝 방향. 의수 끝마디에 고정.

각도 부호: 굽힘(flexion, 손바닥 쪽으로 접힘) 이 + 이다. +y 가 손등이므로 굽힘은 시계방향(CW).
    M → P :  p_P = R(−θ_PIP) · p_M
    D → M :  p_M = O4 + R(−θ_DIP) · p_D

4절 링크 (M 프레임에서 보면 중간 소켓이 '지면')
-------------------------------------------
    O2 = PIP 힌지 (0, 0)                         O4 = DIP 힌지 (중간 소켓 끝)
    A  = 근위 링 위 핀. P 프레임 좌표 A_P 고정  →  A_M = R(+θ_PIP)·A_P    (입력 크랭크 O2A)
    B  = 의수 끝마디 위 핀. D 프레임 좌표 B_D 고정 → B_M = O4 + R(−θ_DIP)·B_D (출력 로커 O4B)
    AB = 커플러 (길이 고정)

    γ = ∠O4 (지면 방향),   θ2 = ∠A_P + θ_PIP − γ,   θ4 = ∠B_D − θ_DIP − γ
    ⇒  θ_DIP = ∠B_D − γ − θ4(θ2)          (θ4 는 fourbar.solve_output_angle 의 프로이덴슈타인 해)
    ⇒  dθ_DIP/dθ_PIP = −ω4/ω2

설계 변수: A_P (2), B_D (2). 커플러 길이와 조립 모드(branch)는 '기준 자세'
(PIP = pip_min, DIP = 목표값) 에서 링크가 정확히 맞도록 정한다 (첫 정밀점을 정확히 만족).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import ATypeConfig, FingerDimensions
from ..geometry import angle_of, norm, point_segment_distance, rotate, segment_segment_distance, wrap_to_pi
from ..targets import target_dip_deg
from .fourbar import (
    GrashofResult,
    coupler_angle,
    grashof,
    output_angle_roots,
    solve_output_angle,
    transmission_angle,
    velocity_ratio,
)


# ---------------------------------------------------------------------------
# 설계안
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ATypeDesign:
    crank_pin: tuple[float, float]  # A_P [mm], P 프레임 (PIP 중심 기준)
    rocker_pin: tuple[float, float]  # B_D [mm], D 프레임 (DIP 힌지 기준)
    dip_pivot: tuple[float, float]  # O4 [mm], M 프레임
    coupler_length: float  # b [mm]
    branch: int  # 조립 모드 σ = ±1

    # 4절 링크 길이 (Norton 표기)
    @property
    def a(self) -> float:
        return float(np.hypot(*self.crank_pin))

    @property
    def b(self) -> float:
        return float(self.coupler_length)

    @property
    def c(self) -> float:
        return float(np.hypot(*self.rocker_pin))

    @property
    def d(self) -> float:
        return float(np.hypot(*self.dip_pivot))

    @property
    def gamma(self) -> float:
        return float(np.arctan2(self.dip_pivot[1], self.dip_pivot[0]))

    def link_lengths(self) -> dict[str, float]:
        return {"a_crank": self.a, "b_coupler": self.b, "c_rocker": self.c, "d_ground": self.d}

    def grashof(self) -> GrashofResult:
        return grashof(self.a, self.b, self.c, self.d)

    def to_dict(self) -> dict:
        return {
            "crank_pin_P_mm": [float(v) for v in self.crank_pin],
            "rocker_pin_D_mm": [float(v) for v in self.rocker_pin],
            "dip_pivot_M_mm": [float(v) for v in self.dip_pivot],
            "coupler_length_mm": float(self.coupler_length),
            "branch": int(self.branch),
            "link_lengths_mm": self.link_lengths(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ATypeDesign":
        return cls(
            crank_pin=tuple(d["crank_pin_P_mm"]),
            rocker_pin=tuple(d["rocker_pin_D_mm"]),
            dip_pivot=tuple(d["dip_pivot_M_mm"]),
            coupler_length=float(d["coupler_length_mm"]),
            branch=int(d["branch"]),
        )

    @classmethod
    def from_reference_pose(
        cls,
        crank_pin,
        rocker_pin,
        dip_pivot,
        pip_ref_deg: float,
        dip_ref_deg: float,
    ) -> "ATypeDesign":
        """기준 자세 (PIP, DIP) 에서 핀이 정확히 맞도록 커플러 길이와 조립 모드를 정한다."""
        a_p = np.asarray(crank_pin, dtype=float)
        b_d = np.asarray(rocker_pin, dtype=float)
        o4 = np.asarray(dip_pivot, dtype=float)
        a_m = rotate(a_p, np.radians(pip_ref_deg))
        b_m = o4 + rotate(b_d, -np.radians(dip_ref_deg))
        length = float(norm(b_m - a_m))
        gamma = float(angle_of(o4))
        theta2 = float(angle_of(a_m)) - gamma
        theta4_true = float(angle_of(b_m - o4)) - gamma
        a, c, d = float(norm(a_p)), float(norm(b_d)), float(norm(o4))
        if min(a, c, d, length) <= 1e-9:
            raise ValueError("퇴화된 설계: 링크 길이가 0 입니다")
        # 기준 자세는 정의상 조립 가능하다. 반올림으로 |arg| 가 1 을 아주 살짝 넘는 경우(토글 자세)만 허용.
        roots, arg = output_angle_roots(theta2, a, length, c, d)
        if abs(float(arg)) > 1.0 + 1e-9:
            raise ValueError("기준 자세에서 조립이 안 됩니다 (내부 오류)")
        errs = {br: abs(float(wrap_to_pi(roots[br] - theta4_true))) for br in (1, -1)}
        best_branch = min(errs, key=errs.get)
        best_err = errs[best_branch]
        if best_err > 1e-6:
            raise ValueError(f"기준 자세의 조립 모드를 찾지 못했습니다 (오차 {best_err:.3g} rad)")
        return cls(
            crank_pin=(float(a_p[0]), float(a_p[1])),
            rocker_pin=(float(b_d[0]), float(b_d[1])),
            dip_pivot=(float(o4[0]), float(o4[1])),
            coupler_length=length,
            branch=best_branch,
        )


def dip_pivot_position(finger: FingerDimensions, end_clearance_mm: float) -> tuple[tuple[float, float], str | None]:
    """의수 DIP 힌지 위치 (M 프레임).

    기본은 건측 중간마디 길이 D17 (반대손과 같은 손가락 길이). 단, 잔존부 끝 + 소켓 벽·힌지 보스
    여유보다 가까우면 힌지를 넣을 자리가 없으므로 뒤로 밀고 경고를 돌려준다 (손가락이 길어짐).
    """
    x = finger.middle_length
    need = finger.stump_length + end_clearance_mm
    warning = None
    if need > x:
        warning = (
            f"잔존부가 길어 DIP 힌지를 {need - x:.1f} mm 뒤로 옮겼습니다 "
            f"(D17={x:.1f} → {need:.1f} mm). 의수 손가락이 반대손보다 그만큼 깁니다."
        )
        x = need
    return (float(x), 0.0), warning


# ---------------------------------------------------------------------------
# 운동 해석
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ATypeMotion:
    pip_deg: np.ndarray  # (N,)
    dip_deg: np.ndarray  # (N,) 조립 불가 지점은 nan
    valid: np.ndarray  # (N,) bool
    assembly_excess: np.ndarray  # (N,)
    transmission_deg: np.ndarray  # (N,) 유효 전달각 min(μ, 180−μ)
    dip_rate: np.ndarray  # (N,) dθ_DIP/dθ_PIP [-]
    crank_pin_M: np.ndarray  # (N, 2)
    rocker_pin_M: np.ndarray  # (N, 2)
    # P 프레임 (세계 좌표, 근위지골 고정)
    crank_pin_P: np.ndarray  # (N, 2)  (상수)
    rocker_pin_P: np.ndarray  # (N, 2)
    dip_pivot_P: np.ndarray  # (N, 2)
    tip_P: np.ndarray  # (N, 2)


def assemblable_coupler_range(design: ATypeDesign, pip_deg) -> tuple[float, float]:
    """주어진 PIP 범위 전체에서 조립되는 커플러 길이 b 의 구간 [lo, hi] (mm). 빈 구간이면 lo > hi.

    크랭크 핀 A 와 DIP 축 O4 사이 거리 L(θ) 와 로커 길이 c 로 삼각형 A-B-O4 가 닫히려면
    |L − c| ≤ b ≤ L + c 이어야 한다 (프로이덴슈타인 |acos 인자| ≤ 1 과 같은 조건).
    핀 위치만 정해진 상태에서 커플러 길이를 조절할 때 탐색 구간으로 쓴다.
    """
    pip = np.radians(np.atleast_1d(np.asarray(pip_deg, dtype=float)))
    a_p = np.asarray(design.crank_pin, dtype=float)
    o4 = np.asarray(design.dip_pivot, dtype=float)
    a_m = rotate(np.broadcast_to(a_p, pip.shape + (2,)), pip)  # M 프레임의 크랭크 핀
    L = np.hypot(*(a_m - o4).T)
    c = design.c
    return float(np.max(np.abs(L - c))), float(np.min(L + c))


def simulate(design: ATypeDesign, finger: FingerDimensions, pip_deg) -> ATypeMotion:
    pip_deg = np.atleast_1d(np.asarray(pip_deg, dtype=float))
    pip = np.radians(pip_deg)
    a_p = np.asarray(design.crank_pin, dtype=float)
    b_d = np.asarray(design.rocker_pin, dtype=float)
    o4 = np.asarray(design.dip_pivot, dtype=float)
    gamma = design.gamma

    theta2 = angle_of(a_p) + pip - gamma
    sol = solve_output_angle(theta2, design.a, design.b, design.c, design.d, design.branch)
    theta4 = sol.theta4
    valid = sol.valid

    dip = wrap_to_pi(angle_of(b_d) - gamma - theta4)
    # 연속성 확보 (±180° 근처에서 감기는 것 방지). nan 구간은 건너뛴다.
    if np.any(valid):
        idx = np.flatnonzero(valid)
        dip_valid = np.unwrap(dip[idx])
        dip = dip.copy()
        dip[idx] = dip_valid
    dip = np.where(valid, dip, np.nan)

    theta3 = coupler_angle(theta2, theta4, design.a, design.c, design.d)
    mu = transmission_angle(theta3, theta4)
    w4_w2 = velocity_ratio(theta2, theta3, theta4, design.a, design.c)

    a_m = rotate(np.broadcast_to(a_p, pip.shape + (2,)), pip)
    b_m = o4 + rotate(np.broadcast_to(b_d, pip.shape + (2,)), -np.nan_to_num(dip))
    tip_m = o4 + rotate(np.broadcast_to(np.array([finger.distal_length, 0.0]), pip.shape + (2,)), -np.nan_to_num(dip))

    def to_p(pts):
        return rotate(pts, -pip)

    nan2 = np.where(valid[:, None], 1.0, np.nan)
    return ATypeMotion(
        pip_deg=pip_deg,
        dip_deg=np.degrees(dip),
        valid=valid,
        assembly_excess=sol.assembly_excess,
        transmission_deg=np.where(valid, np.degrees(mu), np.nan),
        dip_rate=np.where(valid, -w4_w2, np.nan),
        crank_pin_M=a_m,
        rocker_pin_M=b_m * nan2,
        crank_pin_P=np.broadcast_to(a_p, pip.shape + (2,)).copy(),
        rocker_pin_P=to_p(b_m) * nan2,
        dip_pivot_P=to_p(np.broadcast_to(o4, pip.shape + (2,))),
        tip_P=to_p(tip_m) * nan2,
    )


def tip_position_P(finger: FingerDimensions, dip_pivot, pip_deg, dip_deg) -> np.ndarray:
    """주어진 PIP/DIP 각에서 손끝 위치 (P 프레임). 목표 궤적 계산용."""
    pip = np.radians(np.asarray(pip_deg, dtype=float))
    dip = np.radians(np.asarray(dip_deg, dtype=float))
    o4 = np.asarray(dip_pivot, dtype=float)
    tip_d = np.broadcast_to(np.array([finger.distal_length, 0.0]), pip.shape + (2,))
    tip_m = o4 + rotate(tip_d, -dip)
    return rotate(tip_m, -pip)


# ---------------------------------------------------------------------------
# 평가 (오차·제약)
# ---------------------------------------------------------------------------
VIOLATION_LABELS = {
    "assembly": "조립 불가 (실근 없음)",
    "transmission_deg": "전달각 부족 [deg]",
    "envelope_mm": "링크가 손가락 외곽 밖으로 돌출 [mm]",
    "pivot_clearance_mm": "커플러가 PIP/DIP 힌지에 너무 가까움 [mm]",
    "dip_range_deg": "DIP 각이 허용 범위 밖 [deg]",
    "monotonic": "PIP 를 굽히는데 DIP 가 펴짐 (역행)",
    "self_contact_mm": "끝마디가 근위지골과 닿음 [mm]",
    "crank_length_mm": "크랭크(O2A)가 너무 짧음 [mm]",
    "rocker_length_mm": "로커(O4B)가 너무 짧음 [mm]",
}

FEASIBILITY_EPS = 1e-6


@dataclass
class ATypeEvaluation:
    design: ATypeDesign
    motion: ATypeMotion
    target_dip_deg: np.ndarray
    error_deg: np.ndarray
    rms_error_deg: float
    max_abs_error_deg: float
    min_transmission_deg: float
    max_tip_error_mm: float
    max_sensitivity_deg_per_mm: float  # 제작 오차 민감도 max 1/(c·sin μ) [deg/mm]
    violations: dict[str, float]
    tolerance_deg: float

    @property
    def feasible(self) -> bool:
        return all(v <= FEASIBILITY_EPS for v in self.violations.values())

    @property
    def within_tolerance(self) -> bool:
        return bool(np.isfinite(self.max_abs_error_deg) and self.max_abs_error_deg <= self.tolerance_deg)


def capsule_radii(cfg: ATypeConfig, with_shell: bool = True) -> tuple[float, float, float]:
    """근위·중간·끝마디 캡슐 반지름 [mm]. with_shell=True 면 외곽 검사용(껍데기 두께 포함)."""
    f = cfg.finger
    m = cfg.design.shell_margin_mm if with_shell else 0.0
    r_prox = max(f.proximal_height, f.pip_height) / 2.0 + m
    r_mid = f.middle_height / 2.0 + m
    r_dist = f.dip_height / 2.0 + m
    return r_prox, r_mid, r_dist


def evaluate(
    design: ATypeDesign,
    cfg: ATypeConfig,
    pip_deg=None,
    n_coupler_points: int = 11,
    motion: ATypeMotion | None = None,
    compute_tip_error: bool = True,
) -> ATypeEvaluation:
    """설계안 하나를 PIP 운동 범위 전체에서 평가한다 (motion 을 주면 재계산하지 않음)."""
    f, lim = cfg.finger, cfg.design
    if pip_deg is None:
        pip_deg = np.linspace(cfg.motion.pip_min_deg, cfg.motion.pip_max_deg, 201)
    pip_deg = np.asarray(pip_deg, dtype=float)
    if motion is None:
        motion = simulate(design, f, pip_deg)
    target = target_dip_deg(cfg.target, pip_deg)
    valid = motion.valid
    err = motion.dip_deg - target

    v: dict[str, float] = {k: 0.0 for k in VIOLATION_LABELS}
    v["crank_length_mm"] = max(0.0, lim.min_crank_mm - design.a)
    v["rocker_length_mm"] = max(0.0, lim.min_rocker_mm - design.c)
    v["assembly"] = float(np.sum(motion.assembly_excess)) + (0.0 if np.all(valid) else 1e-3)

    if np.any(valid):
        e = err[valid]
        rms = float(np.sqrt(np.mean(e * e)))
        mx = float(np.max(np.abs(e)))
        mu_min = float(np.min(motion.transmission_deg[valid]))
        # 1차 민감도: 커플러 길이(또는 핀 위치의 커플러 방향 성분)가 δ 만큼 틀리면
        # |δθ4| ≈ δ / (c·sin μ). 루프 구속식 |B−A|² = b² 를 θ4 로 미분해 얻는다.
        sin_mu = np.sin(np.radians(motion.transmission_deg[valid]))
        sens = float(np.degrees(np.max(1.0 / (design.c * np.maximum(sin_mu, 1e-9)))))
        if compute_tip_error:  # 최적화 중에는 목적함수에 안 쓰므로 생략 (속도)
            tip_target = tip_position_P(f, design.dip_pivot, pip_deg, target)
            max_tip = float(np.nanmax(norm(motion.tip_P - tip_target)))
        else:
            max_tip = float("nan")

        v["transmission_deg"] = max(0.0, lim.min_transmission_deg - mu_min)
        dip_v = motion.dip_deg[valid]
        v["dip_range_deg"] = max(0.0, lim.dip_min_deg - float(dip_v.min()), float(dip_v.max()) - lim.dip_max_deg)
        v["monotonic"] = max(0.0, -float(np.min(motion.dip_rate[valid])))

        # --- 외곽(돌출) 검사: 커플러 위 점들이 세 마디 캡슐의 합집합 안에 있어야 한다 (M 프레임) ---
        pip = np.radians(pip_deg[valid])
        dip = np.radians(dip_v)
        o2 = np.zeros(2)
        o4 = np.asarray(design.dip_pivot, dtype=float)
        n = pip.size
        prox_end = rotate(np.broadcast_to([-f.proximal_length, 0.0], (n, 2)), pip)
        dist_end = o4 + rotate(np.broadcast_to([f.distal_length, 0.0], (n, 2)), -dip)
        a_m = motion.crank_pin_M[valid]
        b_m = motion.rocker_pin_M[valid]
        t = np.linspace(0.0, 1.0, n_coupler_points)
        pts = a_m[:, None, :] + t[None, :, None] * (b_m - a_m)[:, None, :]  # (n, k, 2)
        r_prox, r_mid, r_dist = capsule_radii(cfg)
        d_prox = point_segment_distance(pts, o2, prox_end[:, None, :]) - r_prox
        d_mid = point_segment_distance(pts, o2, o4) - r_mid
        d_dist = point_segment_distance(pts, o4, dist_end[:, None, :]) - r_dist
        protrusion = np.min(np.stack([d_prox, d_mid, d_dist]), axis=0)
        v["envelope_mm"] = max(0.0, float(np.max(protrusion)))

        # --- 힌지 여유: 커플러 선분과 O2, O4 사이 거리 ---
        clr = np.minimum(point_segment_distance(o2, a_m, b_m), point_segment_distance(o4, a_m, b_m))
        v["pivot_clearance_mm"] = max(0.0, lim.pivot_clearance_mm - float(np.min(clr)))

        # --- 자기 간섭: 끝마디 캡슐 vs 근위지골 캡슐 ---
        gap = segment_segment_distance(o4, dist_end, o2, prox_end) - (r_prox + r_dist)
        v["self_contact_mm"] = max(0.0, -float(np.min(gap)))
    else:
        rms = mx = mu_min = max_tip = sens = float("nan")

    return ATypeEvaluation(
        design=design,
        motion=motion,
        target_dip_deg=target,
        error_deg=err,
        rms_error_deg=rms,
        max_abs_error_deg=mx,
        min_transmission_deg=mu_min,
        max_tip_error_mm=max_tip,
        max_sensitivity_deg_per_mm=sens,
        violations=v,
        tolerance_deg=cfg.target.tolerance_deg,
    )
