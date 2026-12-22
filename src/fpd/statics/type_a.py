"""A형 링크의 정역학 (준정적, 2D 시상면, 마찰 없는 핀, 링크 질량 무시).

하중: 손끝(D 프레임 (D18, 0))에 크기 F 의 힘. 방향은 D 프레임에서 n = (−sin α, cos α),
α = 0 이면 손끝 바닥면에 수직으로 손등 쪽으로 미는 힘(집기 반력, DIP 를 펴려는 방향).

자유물체도 (모두 M 프레임 벡터, 2D 외적 a×b = a_x b_y − a_y b_x, 반시계 +)
--------------------------------------------------------------------------
1) 끝마디 D: 손끝 힘 F(T 점), 커플러 힘 f_c·u (B 점, u = (B−A)/|B−A|), DIP 핀 반력 R4 (O4).
   커플러는 양끝 핀인 2력 부재라 힘이 AB 방향뿐이다.
     O4 모멘트 평형:  (T−O4)×F + (B−O4)×(f_c u) = 0
       ⇒  f_c = −[(T−O4)×F] / [(B−O4)×u]          (f_c > 0: 커플러 압축)
     힘 평형:         R4 = −(F + f_c u)
   (B−O4)×u = c·sin μ 이므로 전달각 μ 가 작을수록 커플러 힘이 커진다 (전달각 하한의 이유).
2) 커플러: A 에서 근위 링을 −f_c u 로 민다.
3) {중간 소켓 + 끝마디 + 커플러} 전체: PIP 에서 근위부(P)가 주는 힘 R2 와 토크 τ.
     R2 = −(F + f_c u),   τ = −[T×F + A×(f_c u)]      (O2 = 원점 기준)
   τ 는 사용자가 PIP 굴곡근으로 내야 하는 토크이다 (해부학 관절이 힘 일부를 받지만 힌지가 다 받는다고 보수적으로 가정).

검산: 가상일의 원리. P 프레임(근위지골 고정)에서 1자유도이므로
     τ = F_P · dT_P/dθ_PIP        (θ 는 rad, F_P 는 P 프레임으로 돌린 손끝 힘)
가 자유물체도의 τ 와 같아야 한다 (tests/test_statics.py).

부품 강도 (해석식, 각 부품의 공칭 응력)
-------------------------------------
커플러 (한쪽당 P = |f_c| / link_sides, 폭 w, 두께 t, 핀 d, 도는 구멍 d_h = d + 헐거움, 끝 반지름 e = w/2, 길이 L = b)
    축응력        σ = P / (w t)
    구멍 순단면   σ_net = P / ((w − d_h) t)          (응력집중은 FEM 으로 확인)
    지압          σ_br = P / (d t)
    전단 찢김     τ_so = P / (2 (e − d_h/2) t)
    좌굴(압축일 때) P_cr = π² E I_min / L²,  I_min = min(w t³, t w³)/12  (양끝 핀, K = 1)
핀 (스테인리스, 1면 전단 가정)   τ = 4P / (π d²)
옆판·귀 구멍 (두께 t_p, 보스 반지름 e)   지압 P/(d t_p), 전단 찢김 P / (2 (e − d_h/2) t_p)
              (소켓 옆판 O2 는 막힌 구멍이라 두께 = t_p − pin_floor)
소켓 옆판 외팔 (소켓 끝 → O4, 길이 l, 뿌리 판 높이 h)   σ = 6 P l / (t_p h²)
끝마디 뿌리 굽힘 (속이 찬 타원 단면, 반높이 a, 반폭 c)
    M = F cos α · (D18 − x_s),   σ = M a / I,  I = π c a³ / 4   ⇒ σ = 4M / (π c a²)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..cad.layout import distal_body_start_mm, layout
from ..config import ATypeConfig
from ..geometry import rotate
from ..kinematics.type_a import ATypeDesign, simulate
from .materials import LOAD_CASES, PIN_MATERIAL, LoadCase


def cross2(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


@dataclass
class LinkForces:
    """PIP 각마다의 힘 [N], 토크 [N·mm]. 벡터는 M 프레임 (N, 2)."""

    pip_deg: np.ndarray
    dip_deg: np.ndarray
    valid: np.ndarray
    tip_force_n: float
    tip_point_M: np.ndarray
    tip_force_M: np.ndarray
    coupler_force_n: np.ndarray  # f_c, + 압축
    coupler_dir_M: np.ndarray  # u = (B − A)/|B − A|
    dip_pin_force_M: np.ndarray  # R4: DIP 핀이 끝마디에 주는 힘
    pip_hinge_force_M: np.ndarray  # R2: 근위부가 PIP 에서 소켓 쪽에 주는 힘
    pip_torque_nmm: np.ndarray  # τ: 근위부가 소켓 쪽에 주는 토크 (사용자 PIP 굴곡 토크)
    crank_pin_M: np.ndarray
    rocker_pin_M: np.ndarray

    @property
    def dip_pin_force_n(self) -> np.ndarray:
        return np.hypot(*self.dip_pin_force_M.T)

    @property
    def pip_hinge_force_n(self) -> np.ndarray:
        return np.hypot(*self.pip_hinge_force_M.T)


def tip_force_direction_D(angle_deg: float) -> np.ndarray:
    a = np.radians(angle_deg)
    return np.array([-np.sin(a), np.cos(a)])


def link_forces(design: ATypeDesign, cfg: ATypeConfig, pip_deg, tip_force_n: float = 1.0) -> LinkForces:
    f = cfg.finger
    pip_deg = np.atleast_1d(np.asarray(pip_deg, dtype=float))
    m = simulate(design, f, pip_deg)
    dip = np.radians(np.nan_to_num(m.dip_deg))
    o4 = np.asarray(design.dip_pivot, dtype=float)
    n = len(pip_deg)

    tip_M = o4 + rotate(np.broadcast_to(np.array([f.distal_length, 0.0]), (n, 2)), -dip)
    F = tip_force_n * rotate(np.broadcast_to(tip_force_direction_D(cfg.analysis.tip_force_angle_deg), (n, 2)), -dip)
    A, B = m.crank_pin_M, np.nan_to_num(m.rocker_pin_M)
    ab = B - A
    u = ab / np.maximum(np.hypot(*ab.T), 1e-12)[:, None]
    lever = cross2(B - o4, u)  # = ±c sin μ
    with np.errstate(divide="ignore", invalid="ignore"):
        fc = -cross2(tip_M - o4, F) / lever
    fc = np.where(m.valid, fc, np.nan)
    fcu = fc[:, None] * u
    r4 = -(F + fcu)
    r2 = -(F + fcu)  # 같은 식이지만 다른 물체의 평형에서 나옴 (아래 τ 와 함께 쓰려고 따로 둔다)
    tau = -(cross2(tip_M, F) + cross2(A, fcu))
    return LinkForces(
        pip_deg=pip_deg,
        dip_deg=m.dip_deg,
        valid=m.valid,
        tip_force_n=tip_force_n,
        tip_point_M=tip_M,
        tip_force_M=F,
        coupler_force_n=fc,
        coupler_dir_M=u,
        dip_pin_force_M=r4,
        pip_hinge_force_M=r2,
        pip_torque_nmm=np.where(m.valid, tau, np.nan),
        crank_pin_M=A,
        rocker_pin_M=B,
    )


def virtual_work_pip_torque(design: ATypeDesign, cfg: ATypeConfig, pip_deg, tip_force_n: float = 1.0, h_deg: float = 1e-3):
    """가상일로 구한 PIP 토크 τ = F_P · dT_P/dθ (검산용, 중앙 차분)."""
    pip_deg = np.atleast_1d(np.asarray(pip_deg, dtype=float))
    f = cfg.finger
    m0 = simulate(design, f, pip_deg)
    mp = simulate(design, f, pip_deg + h_deg)
    mm = simulate(design, f, pip_deg - h_deg)
    dT = (mp.tip_P - mm.tip_P) / np.radians(2 * h_deg)
    dip = np.radians(m0.dip_deg)
    pip = np.radians(pip_deg)
    n = len(pip_deg)
    F_M = tip_force_n * rotate(np.broadcast_to(tip_force_direction_D(cfg.analysis.tip_force_angle_deg), (n, 2)), -dip)
    F_P = rotate(F_M, -pip)
    return np.sum(F_P * dT, axis=1)


# ---------------------------------------------------------------------------
# 강도 점검
# ---------------------------------------------------------------------------
@dataclass
class CheckItem:
    part: str  # 부품
    mode: str  # 파손 형태
    formula: str
    value: float  # 응력 [MPa] (좌굴은 하중 [N])
    allowable: float  # 허용 응력 [MPa] (좌굴은 임계하중 [N])
    pip_deg: float  # 가장 불리한 PIP 각
    unit: str = "MPa"

    @property
    def safety_factor(self) -> float:
        return float("inf") if self.value <= 0 else self.allowable / self.value


@dataclass
class StrengthReport:
    load_case: LoadCase
    required_sf: float
    items: list[CheckItem]
    max_coupler_force_n: float  # 커플러 전체 (양쪽 합)
    max_coupler_compression: bool
    max_dip_pin_force_n: float
    max_pip_hinge_force_n: float
    max_pip_torque_nmm: float
    worst_pip_deg: float
    notes: list[str] = field(default_factory=list)

    @property
    def min_safety_factor(self) -> float:
        return min(i.safety_factor for i in self.items)

    @property
    def critical(self) -> CheckItem:
        return min(self.items, key=lambda i: i.safety_factor)

    @property
    def ok(self) -> bool:
        return self.min_safety_factor >= self.required_sf


def _argmax(values: np.ndarray, pip: np.ndarray) -> tuple[float, float]:
    v = np.where(np.isfinite(values), values, -np.inf)
    i = int(np.argmax(v))
    return float(v[i]), float(pip[i])


def strength_checks(
    design: ATypeDesign, cfg: ATypeConfig, load_case: LoadCase, pip_deg=None
) -> StrengthReport:
    p = cfg.parts
    f = cfg.finger
    mat = load_case.material
    if pip_deg is None:
        pip_deg = np.linspace(cfg.motion.pip_min_deg, cfg.motion.pip_max_deg, 101)
    lf = link_forces(design, cfg, pip_deg, load_case.tip_force_n)
    pip = lf.pip_deg
    sides = p.link_sides
    d = p.pin_diameter_mm
    w, t, tp = p.link_width_mm, p.link_thickness_mm, p.plate_thickness_mm
    dh = p.running_hole_mm  # 구멍 지름 (지압은 핀 지름 d, 남은 살은 구멍 지름 dh 로 계산)
    t_o2 = tp - p.pin_floor_mm  # 소켓 옆판에 PIP 핀이 박힌 깊이
    e_link = w / 2.0
    e_boss = p.boss_radius_mm
    S, Ssh = mat.strength_mpa, 0.5 * mat.strength_mpa  # 출력물 전단 허용 ≈ 0.5 σ (트레스카)
    pin_tau = PIN_MATERIAL.shear_strength_mpa

    P_link = np.abs(lf.coupler_force_n) / sides
    P_o4 = lf.dip_pin_force_n / 2.0  # DIP 핀은 양쪽 귀가 나눠 받음
    P_o2 = lf.pip_hinge_force_n / 2.0
    items: list[CheckItem] = []

    def add(part, mode, formula, arr, allow, unit="MPa"):
        v, at = _argmax(arr, pip)
        items.append(CheckItem(part, mode, formula, v, allow, at, unit))

    add("커플러", "축응력", "P/(w·t)", P_link / (w * t), S)
    add("커플러", "구멍 순단면 인장", "P/((w−d_h)·t)", P_link / ((w - dh) * t), S)
    add("커플러", "구멍 지압", "P/(d·t)", P_link / (d * t), S)
    add("커플러", "끝 전단 찢김", "P/(2(e−d_h/2)t)", P_link / (2 * (e_link - dh / 2) * t), Ssh)
    comp = np.where(lf.coupler_force_n > 0, P_link, 0.0)
    if np.nanmax(comp) > 0:
        I_min = min(w * t**3, t * w**3) / 12.0
        p_cr = np.pi**2 * mat.youngs_modulus_mpa * I_min / design.coupler_length**2
        add("커플러", "좌굴 (압축)", "π²EI/L²", comp, p_cr, unit="N")
    add("핀 A·B (스테인리스)", "전단", "4P/(πd²)", 4 * P_link / (np.pi * d**2), pin_tau)
    add("핀 O4 DIP (스테인리스)", "전단", "4P/(πd²)", 4 * P_o4 / (np.pi * d**2), pin_tau)
    add("핀 O2 PIP (스테인리스)", "전단", "4P/(πd²)", 4 * P_o2 / (np.pi * d**2), pin_tau)
    add("근위 링 옆판 (A 구멍)", "지압", "P/(d·t_p)", P_link / (d * tp), S)
    add("근위 링 옆판 (A 구멍)", "전단 찢김", "P/(2(e−d_h/2)t_p)", P_link / (2 * (e_boss - dh / 2) * tp), Ssh)
    add("끝마디 귀 (B 구멍)", "지압", "P/(d·t_p)", P_link / (d * tp), S)
    add("끝마디 귀 (O4 구멍)", "지압", "P/(d·t_p)", P_o4 / (d * tp), S)
    add("끝마디 귀 (O4 구멍)", "전단 찢김", "P/(2(e−d_h/2)t_p)", P_o4 / (2 * (e_boss - dh / 2) * tp), Ssh)
    add("중간 소켓 옆판 (O4 구멍)", "지압", "P/(d·t_p)", P_o4 / (d * tp), S)
    add("중간 소켓 옆판 (O2 구멍)", "지압", "P/(d·(t_p−바닥))", P_o2 / (d * t_o2), S)
    # 1층 옆판이 소켓 끝에서 O4 까지 외팔보로 뻗은 부분 (힘 방향과 무관하게 전부 굽힘으로 보는 보수적 가정)
    lay = layout(design, cfg)
    arm = max(float(design.dip_pivot[0]) - lay.socket_end, 0.0)
    h_root = lay.socket_plate_root_depth()
    add("중간 소켓 옆판 (O4 쪽 외팔)", "굽힘", "6·P·l/(t_p·h²)", 6 * P_o4 * arm / (tp * h_root**2), S)

    # 끝마디 뿌리 굽힘 (속이 찬 타원 단면)
    xs = distal_body_start_mm(cfg)
    frac = np.clip(xs / f.distal_length, 0.0, 1.0)
    a = 0.5 * ((1 - frac) * f.dip_height + frac * f.tip_height)
    c = 0.5 * ((1 - frac) * f.dip_width + frac * f.tip_width)
    alpha = np.radians(cfg.analysis.tip_force_angle_deg)
    M = load_case.tip_force_n * np.cos(alpha) * max(f.distal_length - xs, 0.0)
    sig = 4 * M / (np.pi * c * a**2) + load_case.tip_force_n * abs(np.sin(alpha)) / (np.pi * a * c)
    items.append(CheckItem("끝마디 몸통 뿌리", "굽힘 (속찬 타원)", "4M/(πca²)", float(sig), S, float("nan")))

    fc_abs = np.abs(lf.coupler_force_n)
    fmax, at = _argmax(fc_abs, pip)
    i = int(np.nanargmax(np.where(np.isfinite(fc_abs), fc_abs, -np.inf)))
    notes = [mat.note]
    if sides == 1:
        notes.append("커플러가 한쪽뿐이면 링크·핀에 비틀림·굽힘이 추가로 생긴다 (이 계산에는 없음).")
    else:
        notes.append("양쪽 커플러가 힘을 반씩 나눈다고 가정. 조립 오차로 한쪽에 60~70% 가 걸릴 수 있다.")
    return StrengthReport(
        load_case=load_case,
        required_sf=cfg.analysis.required_safety_factor,
        items=items,
        max_coupler_force_n=fmax,
        max_coupler_compression=bool(lf.coupler_force_n[i] > 0),
        max_dip_pin_force_n=_argmax(lf.dip_pin_force_n, pip)[0],
        max_pip_hinge_force_n=_argmax(lf.pip_hinge_force_n, pip)[0],
        max_pip_torque_nmm=_argmax(np.abs(lf.pip_torque_nmm), pip)[0],
        worst_pip_deg=at,
        notes=notes,
    )


def all_load_cases(design: ATypeDesign, cfg: ATypeConfig) -> list[StrengthReport]:
    return [strength_checks(design, cfg, lc) for lc in LOAD_CASES]
