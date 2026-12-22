"""A형 부품별 FEM 설정: 커플러, 끝마디, 근위 링, 중간 소켓.

하중은 정역학(fpd.statics)에서 가장 불리한 자세(커플러 힘 최대)의 값을 그대로 쓴다.

구멍을 '완전 고정' 하면 고정면 가장자리에 수치 특이점이 생겨 최댓값이 메쉬에 따라 끝없이 커진다.
그래서 모든 핀 힘(반력 포함)을 구멍 면 지압(cos 분포)으로 넣고, 하중이 스스로 평형이 되게 맞춘 뒤
강체 운동만 3-2-1 최소 구속으로 막는다 (자유물체 해석). 구속 반력이 0 에 가까운지 함께 확인한다.

커플러 (자기 프레임: A 구멍 = 원점, B 구멍 = (b, 0))
    B 구멍 지압 F = |f_c|/커플러 수 (압축이면 −x 방향), A 구멍 지압 −F. 두 힘이 한 직선 위라 정확히 평형.
끝마디 (D 프레임: O4 = 원점)
    B 구멍(양쪽, 반씩) 커플러 힘 f_c·u, 손끝 바닥 패드에 집기 반력, O4 구멍(양쪽, 반씩) 반력 R4 = −(합).
    패드 합력의 실제 작용점은 손끝점(D18, 0)보다 몸쪽이라, O4 모멘트가 0 이 되도록 패드 힘 크기를
    키운다 (커플러 힘은 정역학 값 그대로 유지 → 보수적).
근위 링 (P 프레임: O2 = 원점)
    A 구멍에 커플러 힘 −f_c·u, O2 구멍에 소켓이 미는 힘 F + f_c·u. 남는 합력 F 와 O2 모멘트는
    손가락(근위지골)이 링 안쪽 면을 눌러 받는다 (손가락 접촉, 아래).
중간 소켓 (M 프레임: O2 = 원점)
    O4 구멍에 끝마디가 미는 힘 F + f_c·u, O2 구멍에 그 반대. 남는 짝힘(= 사용자 PIP 토크 τ)은
    잔존부가 소켓 안쪽 면을 눌러 받는다.
잔존부 분담 (contact="shared", 기본)
    정역학은 PIP 힌지가 힘을 다 받고 잔존부는 순수 짝힘만 준다고 본다 (contact="hinge"). 실제로는 잔존부가 소켓을
    손바닥 쪽으로 민 힘 N 만큼 힌지와 링이 되받을 수 있어 답이 하나가 아니다 (부정정). 링과 소켓이 같은 피부 스프링
    위에 있다고 보고, 두 접촉면의 스프링 에너지 ∫p²dA 가 최소인 N 을 쓴다. 힌지가 전하는 힘은 F + f_c·u + N 이 된다.
    손가락 토크 τ 와 커플러 힘은 두 가정에서 같다.
손가락 접촉
    손가락을 강체, 피부를 고른 스프링으로 보고 (윙클러), 누르기만 하는 압력 p = max(0, −n·(δ + ω×r)) 를 넣는다.
    δ_y 와 ω 는 합력 y 와 모멘트 z 가 평형이 되게 푼다. 축방향(x) 힘은 벽면에 고르게 퍼진 마찰로 받는다고 본다.

한계 (부정적 의견)
    - 핀은 층 사이를 건너는 1면 전단이라 실제로는 판 두께 방향으로 압력이 치우친다. 여기서는 두께 방향으로 고르다고 본다.
    - 손가락 접촉압은 강체 손가락 + 고른 피부 가정이다. 뼈가 가까운 손등 쪽은 실제 압력이 더 높을 수 있다.
    - 핀 접촉을 cos 분포 압력으로 근사한다. 실제는 핀-구멍 틈에 따라 접촉각이 더 좁아 지압 응력이 더 클 수 있다.
    - 출력물을 등방성 선형 탄성으로 본다. FDM 의 층간 약함, 채움(infill)률은 반영 안 됨 (100% 채움 가정).
    - 고정 경계 모서리에는 수치적 특이점이 있어 최댓값이 메쉬에 따라 커질 수 있다 → 99.5% 값도 함께 본다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..cad.layout import layout
from ..config import ATypeConfig
from ..geometry import rotate
from ..kinematics.type_a import ATypeDesign
from ..statics.materials import LoadCase
from ..statics.type_a import cross2, link_forces
from .mesh import Refinement, TetMesh, mesh_occ_shape
from .solver import FEMResult, LinearElasticModel, SurfaceLoad


@dataclass
class PartFEM:
    part: str
    load_case: LoadCase
    result: FEMResult
    pip_deg: float
    loads: dict[str, np.ndarray]  # 이름 → 합력 (3,)
    required_sf: float
    notes: list[str] = field(default_factory=list)
    contact_pressure_mpa: float | None = None  # 손가락·잔존부에 닿는 최대 압력 (링·소켓만)

    @property
    def material(self):
        return self.load_case.material

    @property
    def safety_factor(self) -> float:
        return self.material.strength_mpa / max(self.result.max_von_mises, 1e-12)

    @property
    def safety_factor_p995(self) -> float:
        return self.material.strength_mpa / max(self.result.percentile_von_mises(99.5), 1e-12)

    @property
    def ok(self) -> bool:
        return self.safety_factor >= self.required_sf


def _facet_normals(model: LinearElasticModel, facets: np.ndarray) -> np.ndarray:
    """경계 면의 **바깥 방향** 단위 법선 (n, 3).

    skfem 의 면 꼭짓점 순서는 번호순 정렬이라 외적 부호가 메쉬 번호에 따라 바뀐다.
    면에 붙은 사면체의 중심에서 멀어지는 쪽으로 부호를 맞춘다."""
    m = model.mesh
    p = m.p[:, m.facets[:, facets]]  # (3, 3, n)
    n = np.cross((p[:, 1] - p[:, 0]).T, (p[:, 2] - p[:, 0]).T)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    tet = m.f2t[0, facets]
    tet_c = m.p[:, m.t[:, tet]].mean(axis=1).T  # (n, 3)
    face_c = p.mean(axis=1).T
    flip = np.einsum("ij,ij->i", n, face_c - tet_c) < 0
    n[flip] *= -1.0
    return n


def hole_facets(model: LinearElasticModel, center, r: float, zmin: float = -np.inf, zmax: float = np.inf, tol: float = 0.12):
    """z 축 원기둥 구멍 면: 중점이 반지름 r 근처이고 법선이 거의 수평인 경계 면."""
    cx, cy = center

    def pred(x):
        rr = np.hypot(x[0] - cx, x[1] - cy)
        return (np.abs(rr - r) < tol) & (x[2] >= zmin) & (x[2] <= zmax)

    f = model.boundary_facets(pred)
    if len(f) == 0:
        return f
    nz = np.abs(_facet_normals(model, f)[:, 2])
    return f[nz < 0.3]


def worst_pose(design: ATypeDesign, cfg: ATypeConfig, load_case: LoadCase, pip_deg: float | None = None):
    """커플러 힘이 가장 큰 자세. pip_deg 를 주면 그 자세."""
    pip = np.linspace(cfg.motion.pip_min_deg, cfg.motion.pip_max_deg, 101) if pip_deg is None else [pip_deg]
    lf = link_forces(design, cfg, pip, load_case.tip_force_n)
    if not np.any(np.isfinite(lf.coupler_force_n)):
        raise ValueError("링크가 조립되는 자세가 없습니다")
    i = int(np.nanargmax(np.where(np.isfinite(lf.coupler_force_n), np.abs(lf.coupler_force_n), -np.inf)))
    return lf, i


def mesh_coupler(design: ATypeDesign, cfg: ATypeConfig) -> TetMesh:
    from ..cad.type_a import coupler_link

    a = cfg.analysis
    r = cfg.parts.running_hole_mm / 2
    ref = tuple(Refinement(c, r + 1.5, a.fem_hole_mesh_size_mm) for c in ((0.0, 0.0), (design.coupler_length, 0.0)))
    return mesh_occ_shape(coupler_link(design, cfg), min(a.fem_mesh_size_mm, cfg.parts.link_thickness_mm / 2), ref)


def mesh_distal(design: ATypeDesign, cfg: ATypeConfig) -> TetMesh:
    from ..cad.type_a import distal_segment

    a = cfg.analysis
    L = layout(design, cfg)
    lug = min(a.fem_mesh_size_mm, max(2.5 * a.fem_hole_mesh_size_mm, cfg.parts.plate_thickness_mm / 2))
    ref = tuple(Refinement(c, L.r_boss + 0.5, a.fem_hole_mesh_size_mm) for c in ((0.0, 0.0), design.rocker_pin))
    # 귀 전체(핀 둘을 잇는 판)는 판 두께에 요소 2개 이상
    span = float(np.hypot(*design.rocker_pin)) / 2 + L.r_boss + 1.0
    mid = (design.rocker_pin[0] / 2, design.rocker_pin[1] / 2)
    ref += (Refinement(mid, span, lug),)
    return mesh_occ_shape(distal_segment(design, cfg, L), a.fem_mesh_size_mm, ref)


def coupler_fem(design: ATypeDesign, cfg: ATypeConfig, load_case: LoadCase, mesh: TetMesh | None = None) -> PartFEM:
    mesh = mesh or mesh_coupler(design, cfg)
    lf, i = worst_pose(design, cfg, load_case)
    P = abs(float(lf.coupler_force_n[i])) / cfg.parts.link_sides
    compression = lf.coupler_force_n[i] > 0
    mat = load_case.material
    model = LinearElasticModel(mesh, mat.youngs_modulus_mpa, mat.poisson)
    r = cfg.parts.running_hole_mm / 2
    hole_a = hole_facets(model, (0.0, 0.0), r)
    hole_b = hole_facets(model, (design.coupler_length, 0.0), r)
    F = np.array([-P if compression else P, 0.0, 0.0])
    loads = [
        SurfaceLoad(hole_b, F, "bearing", (design.coupler_length, 0.0), "B 핀"),
        SurfaceLoad(hole_a, -F, "bearing", (0.0, 0.0), "A 핀"),
    ]
    res = model.solve(None, loads, free_body=True)
    notes = [f"{'압축' if compression else '인장'} {P:.1f} N (커플러 1개), PIP {lf.pip_deg[i]:.0f}°"]
    return PartFEM("커플러", load_case, res, float(lf.pip_deg[i]), {"B 핀": F, "A 핀": -F}, cfg.analysis.required_safety_factor, notes)


def distal_fem(design: ATypeDesign, cfg: ATypeConfig, load_case: LoadCase, mesh: TetMesh | None = None) -> PartFEM:
    mesh = mesh or mesh_distal(design, cfg)
    lf, i = worst_pose(design, cfg, load_case)
    mat = load_case.material
    model = LinearElasticModel(mesh, mat.youngs_modulus_mpa, mat.poisson)
    L = layout(design, cfg)
    dip = np.radians(float(lf.dip_deg[i]))
    to_D = lambda v: rotate(np.asarray(v, dtype=float), dip)  # M → D 벡터 (R(+φ))
    f_cu = to_D(lf.coupler_force_n[i] * lf.coupler_dir_M[i])
    f_tip = to_D(lf.tip_force_M[i])
    # 커플러가 걸리는 귀: 양쪽(2) 이면 반씩, 한쪽(1) 이면 +z 귀에 전부 (3D 모델과 같게)
    n_sides = cfg.parts.link_sides
    if n_sides not in (1, 2):
        raise ValueError("parts.link_sides 는 1 또는 2 여야 합니다")
    side_z = {+1: (L.z2 - 0.05, L.z2o + 0.05), -1: (-L.z2o - 0.05, -L.z2 + 0.05)}
    b_share = {+1: 1.0, -1: 0.0} if n_sides == 1 else {+1: 0.5, -1: 0.5}
    loads: list[SurfaceLoad] = []
    named: dict[str, np.ndarray] = {}
    o4_holes = {s: hole_facets(model, (0.0, 0.0), L.r_run, *side_z[s]) for s in (+1, -1)}
    b_force = {}
    for s in (+1, -1):
        b_force[s] = np.array([*(f_cu * b_share[s]), 0.0])
        if b_share[s] == 0.0:
            continue
        fb = hole_facets(model, design.rocker_pin, L.r_press, *side_z[s])
        loads.append(SurfaceLoad(fb, b_force[s], "bearing", tuple(design.rocker_pin), f"B 핀 {'+' if s > 0 else '−'}z"))
        named[loads[-1].name] = b_force[s]
    # 손끝 바닥(손바닥 쪽) 패드: 끝 5 mm, 법선이 손바닥 쪽
    Ld = cfg.finger.distal_length

    def pad(x):
        return (x[0] > Ld - 5.0) & (x[1] < 0.0)

    pf = model.boundary_facets(pad)
    if len(pf):
        nrm = _facet_normals(model, pf)
        pf = pf[nrm[:, 1] < -0.4]
    Ft = np.array([*f_tip, 0.0])
    # 패드 힘을 O4 모멘트 평형이 되게 키운다 (O4 지압의 합력은 O4 를 지나므로 모멘트 0)
    m_b = sum(model.load_moment(model.load_vector([ld])[0])[2] for ld in loads)
    m_pad = model.load_moment(model.load_vector([SurfaceLoad(pf, Ft, "uniform", name="패드")])[0])[2]
    scale = -m_b / m_pad if abs(m_pad) > 1e-12 else 1.0
    if not 0.5 < scale < 3.0:
        raise RuntimeError(f"손끝 패드 하중 보정 배율이 이상합니다 ({scale:.2f})")
    Ft = Ft * scale
    loads.append(SurfaceLoad(pf, Ft, "uniform", name="손끝 집기 하중"))
    named["손끝 집기 하중"] = Ft
    # O4 반력: 각 귀가 자기 쪽 B 힘과 패드 힘의 절반을 받는다 (패드는 z=0 대칭, 두 귀는 ±z 대칭이라
    # 이렇게 나누면 x·y 축 모멘트도 평형. 한쪽 커플러면 +z 귀가 커플러 힘을 다 받음)
    for s in (+1, -1):
        R = -(b_force[s] + Ft / 2.0)
        loads.append(SurfaceLoad(o4_holes[s], R, "bearing", (0.0, 0.0), f"O4 핀 {'+' if s > 0 else '−'}z"))
        named[loads[-1].name] = R
    res = model.solve(None, loads, free_body=True)
    notes = [
        f"PIP {lf.pip_deg[i]:.0f}° / DIP {lf.dip_deg[i]:.0f}°, 커플러 {lf.coupler_force_n[i]:+.1f} N (+압축)"
        + (", 한쪽 커플러: +z 귀가 전부 받음" if n_sides == 1 else ""),
        f"손끝 패드 하중 {np.linalg.norm(Ft):.1f} N (손끝점 기준 {load_case.tip_force_n:.0f} N 을 패드 중심 모멘트로 환산, ×{scale:.2f})",
    ]
    return PartFEM("끝마디", load_case, res, float(lf.pip_deg[i]), named, cfg.analysis.required_safety_factor, notes)


# ---------------------------------------------------------------------------
# 근위 링 · 중간 소켓
# ---------------------------------------------------------------------------
def _plate_refinements(centers, r_pin: float, r_boss: float, z0: float, z1: float, size: float) -> tuple[Refinement, ...]:
    """양쪽 옆판의 구멍 둘레는 size, 보스 전체는 그 2배로 촘촘하게 (몸통 속까지 촘촘해지지 않게 z 구간을 제한)."""
    out = []
    for c in centers:
        for a, b in ((z0, z1), (-z1, -z0)):
            z = (a - 0.2, b + 0.2)
            out += [Refinement(tuple(c), r_pin + 1.0, size, z), Refinement(tuple(c), r_boss + 0.5, 2.0 * size, z)]
    return tuple(out)


def _shell_size(cfg: ATypeConfig) -> float:
    """껍데기 벽·옆판 두께에 2차 요소가 1.5개쯤 들어가는 크기."""
    return min(cfg.analysis.fem_mesh_size_mm, min(cfg.parts.shell_wall_mm, cfg.parts.plate_thickness_mm) / 1.5)


def mesh_ring(design: ATypeDesign, cfg: ATypeConfig) -> TetMesh:
    from ..cad.type_a import proximal_ring

    L = layout(design, cfg)
    ref = _plate_refinements(((0.0, 0.0), design.crank_pin), L.r_pin, L.r_boss, L.z2, L.z2o, cfg.analysis.fem_hole_mesh_size_mm)
    return mesh_occ_shape(proximal_ring(design, cfg, L), _shell_size(cfg), ref)


def mesh_socket(design: ATypeDesign, cfg: ATypeConfig) -> TetMesh:
    from ..cad.type_a import middle_socket

    L = layout(design, cfg)
    ref = _plate_refinements(((0.0, 0.0), design.dip_pivot), L.r_pin, L.r_boss, L.z1, L.z1o, cfg.analysis.fem_hole_mesh_size_mm)
    return mesh_occ_shape(middle_socket(design, cfg, L), _shell_size(cfg), ref)


def _cavity_facets(model: LinearElasticModel, x0: float, x1: float, start, end, tol: float = 0.6) -> np.ndarray:
    """손가락 자리 옆면: x0 의 (반높이, 반폭) start 에서 x1 의 end 로 이어지는 타원 벽 중 안쪽을 보는 면."""
    def half(x, i):
        return start[i] + (end[i] - start[i]) * np.clip((x - x0) / (x1 - x0), 0.0, 1.0)

    def pred(x):
        a, b = half(x[0], 0), half(x[0], 1)
        rho = np.hypot(x[1] / a, x[2] / b)
        return (np.abs(rho - 1.0) * np.minimum(a, b) < tol) & (x[0] > x0) & (x[0] < x1)

    f = model.boundary_facets(pred)
    if len(f) == 0:
        return f
    m = model.mesh
    c = m.p[:, m.facets[:, f]].mean(axis=1)
    n = _facet_normals(model, f)
    radial = np.stack([c[1] / half(c[0], 0) ** 2, c[2] / half(c[0], 1) ** 2])
    radial /= np.linalg.norm(radial, axis=0)
    return f[n[:, 1] * radial[0] + n[:, 2] * radial[1] < -0.9]


@dataclass(frozen=True)
class ContactSurface:
    """손가락이 닿는 벽을 조각으로 나눈 것: 중심 (n, 3), 부품 바깥 방향 법선 (n, 3), 넓이 (n,)."""

    center: np.ndarray
    normal: np.ndarray
    area: np.ndarray


@dataclass(frozen=True)
class ContactPressure:
    pressure: np.ndarray  # 조각마다 [MPa]
    friction: float  # 축방향 고른 마찰 응력 [MPa] (부호 = x 방향)

    def energy(self, surf: ContactSurface) -> float:
        """∫p² dA (스프링 에너지에 비례)."""
        return float(surf.area @ self.pressure**2)


def finger_pressure(surf: ContactSurface, force_xy, moment_z: float) -> ContactPressure:
    """손가락이 안쪽 면에 주는 압력. 합력 (Fx, Fy) 와 원점 기준 모멘트 Mz 가 주어진 값이 되게 한다."""
    c, n, area = surf.center, surf.normal, surf.area
    xc = float(area @ c[:, 0] / area.sum())
    arm = float(np.ptp(c[:, 0])) / 2.0
    # 손가락의 단위 운동 (δ_y, ω·arm) 이 면을 누르는 깊이
    G = np.stack([-n[:, 1], (-n[:, 1] * (c[:, 0] - xc) + n[:, 0] * c[:, 1]) / arm], axis=1)
    fx, fy = map(float, force_xy)

    def friction(press):
        return (fx + (press * area) @ n[:, 0]) / area.sum()

    def resultant(press):
        """압력 + 마찰의 (Fy, 면 중심 기준 Mz / arm)."""
        t = -press[:, None] * n
        t[:, 0] += friction(press)
        return np.array([area @ t[:, 1], area @ ((c[:, 0] - xc) * t[:, 1] - c[:, 1] * t[:, 0]) / arm])

    # 마찰의 Fx 몫은 압력과 무관한 상수라 따로 뺀다 → 나머지는 압력에 선형
    base = resultant(np.zeros(len(area)))
    target = np.array([fy, (moment_z - xc * fy) / arm]) - base
    scale = float(np.abs(target).max())
    if scale < 1e-12:
        return ContactPressure(np.zeros(len(area)), friction(np.zeros(len(area))))

    def tangent(on):
        return np.stack([resultant(np.where(on, g, 0.0)) - base for g in G.T], axis=1)

    def residual(q):
        return resultant(np.maximum(G @ q, 0.0)) - base - target

    q = np.linalg.solve(tangent(np.ones(len(area), dtype=bool)), target)
    for _ in range(100):
        res = residual(q)
        if np.abs(res).max() < 1e-10 * scale:
            press = np.maximum(G @ q, 0.0)
            return ContactPressure(press, friction(press))
        step = np.linalg.solve(tangent(G @ q > 0), res)
        a = 1.0  # 닿는 면이 바뀌며 되튀지 않게 잔차가 줄 때까지 걸음을 반으로
        while a > 1e-4 and np.abs(residual(q - a * step)).max() >= np.abs(res).max():
            a *= 0.5
        q = q - a * step
    raise RuntimeError("손가락 접촉 압력이 평형을 이루지 못했습니다")


def _facet_surface(model: LinearElasticModel, facets: np.ndarray) -> ContactSurface:
    if len(facets) == 0:
        raise ValueError("손가락이 닿는 면을 찾지 못했습니다")
    p = model.mesh.p[:, model.mesh.facets[:, facets]]
    area = 0.5 * np.linalg.norm(np.cross((p[:, 1] - p[:, 0]).T, (p[:, 2] - p[:, 0]).T), axis=1)
    return ContactSurface(p.mean(axis=1).T, _facet_normals(model, facets), area)


def contact_surfaces(design: ATypeDesign, cfg: ATypeConfig, nx: int = 40, nt: int = 90) -> tuple[ContactSurface, ContactSurface]:
    """메쉬 없이 치수만으로 만든 (링, 소켓) 접촉면. 잔존부 분담 N 을 정하는 데만 쓴다."""
    L, f = layout(design, cfg), cfg.finger

    def wall(x0, x1, start, end, keep):
        x = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
        t = (np.arange(nt) + 0.5) * 2 * np.pi / nt
        x, t = (v.ravel() for v in np.meshgrid(x, t, indexing="ij"))
        s = x / x1 if start != end else np.zeros_like(x)  # 소켓은 x = 0 에서 start
        da, db = end[0] - start[0], end[1] - start[1]
        a, b = start[0] + da * s, start[1] + db * s
        ds = 1.0 / x1 if start != end else 0.0
        tx = np.stack([np.ones_like(x), da * ds * np.cos(t), db * ds * np.sin(t)], axis=1)
        tt = np.stack([np.zeros_like(x), -a * np.sin(t), b * np.cos(t)], axis=1)
        nv = np.cross(tx, tt)
        c = np.stack([x, a * np.cos(t), b * np.sin(t)], axis=1)
        nv *= -np.sign(np.einsum("ij,ij->i", nv[:, 1:], c[:, 1:]))[:, None]  # 부품 바깥 = 손가락 쪽
        mag = np.linalg.norm(nv, axis=1)
        k = keep(c)
        return ContactSurface(c[k], (nv / mag[:, None])[k], (mag * (x1 - x0) / nx * 2 * np.pi / nt)[k])

    ring = wall(*L.ring_x, L.ring_inner, L.ring_inner, lambda c: np.ones(len(c), dtype=bool))
    x0, x1, start, end = _stump_cavity(cfg)
    open_x = L.socket_start + 0.4 * f.stump_length  # 손바닥 쪽은 여기까지 열려 있다 (cad.type_a.middle_socket)
    miter = np.tan(np.radians(L.dip_miter_deg))
    o4 = design.dip_pivot

    def keep(c):
        return (c[:, 1] > min(o4[1], 0.0)) | ((c[:, 0] > open_x) & (c[:, 0] < o4[0] + (c[:, 1] - o4[1]) * miter))

    return ring, wall(L.socket_start, x1, start, end, keep)


def _stump_cavity(cfg: ATypeConfig):
    """잔존부 자리: (x0, x1, x0 의 (반높이, 반폭), x1 의 (반높이, 반폭))."""
    f, fit = cfg.finger, cfg.parts.fit_clearance_mm
    return (
        0.0,
        f.stump_length + fit,
        (f.stump_height / 2 + fit, f.stump_width / 2 + fit),
        (f.stump_tip_height / 2 + fit, f.stump_tip_width / 2 + fit),
    )


CONTACT_MODES = ("shared", "hinge")


def stump_side_force(design: ATypeDesign, cfg: ATypeConfig, lf, i: int, contact: str = "shared") -> float:
    """잔존부가 소켓에 주는 y 방향 합력 N [N] (M 프레임). contact="hinge" 면 0 (정역학 가정 그대로)."""
    if contact == "hinge":
        return 0.0
    if contact != "shared":
        raise ValueError(f"contact 는 {CONTACT_MODES} 중 하나여야 합니다")
    from scipy.optimize import minimize_scalar

    ring, socket = contact_surfaces(design, cfg)
    pip = np.radians(float(lf.pip_deg[i]))
    f_cu = lf.coupler_force_n[i] * lf.coupler_dir_M[i]
    hinge = f_cu + lf.tip_force_M[i]
    m_socket = -float(cross2(design.dip_pivot, hinge))
    f_cu_P = rotate(f_cu, -pip)
    m_ring = float(cross2(design.crank_pin, f_cu_P))

    def energy(N):
        on_ring = f_cu_P - rotate(hinge + np.array([0.0, N]), -pip)
        return (
            finger_pressure(socket, (0.0, N), m_socket).energy(socket) + finger_pressure(ring, on_ring, m_ring).energy(ring)
        )

    # N 의 크기는 짝힘 / 소켓 반길이를 넘지 않는다
    lim = 2.0 * abs(m_socket) / cfg.finger.stump_length
    return float(minimize_scalar(energy, bounds=(-lim, lim), method="bounded", options={"xatol": 1e-3 * lim}).x)


def _side_forces(cfg: ATypeConfig, f_cu: np.ndarray, f_rest: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """옆판(±z)마다 (커플러 몫, 커플러 몫 + f_rest 의 절반). 끝마디 해석과 같은 나눔."""
    n_sides = cfg.parts.link_sides
    if n_sides not in (1, 2):
        raise ValueError("parts.link_sides 는 1 또는 2 여야 합니다")
    share = {+1: 1.0, -1: 0.0} if n_sides == 1 else {+1: 0.5, -1: 0.5}
    return {s: (np.array([*(share[s] * f_cu), 0.0]), np.array([*(share[s] * f_cu + f_rest / 2.0), 0.0])) for s in (+1, -1)}


def _shell_poses(design: ATypeDesign, cfg: ATypeConfig, load_case: LoadCase, pip_deg: float | None):
    """풀어 볼 자세. 껍데기 부품은 손가락 접촉이 자세마다 달라 커플러 힘이 최대인 자세가 최악이 아닐 수 있다
    → 그 자세와 굽힘 범위를 4등분한 자세 5개를 모두 푼다 (기본 설계의 링은 75° 가 최악, 50°·100° 보다 30% 넘게 큼)."""
    if pip_deg is not None:
        return [worst_pose(design, cfg, load_case, pip_deg)]
    lf, i = worst_pose(design, cfg, load_case)
    ok = np.flatnonzero(np.isfinite(lf.coupler_force_n))
    quarters = ok[np.linspace(0, len(ok) - 1, 5).round().astype(int)]
    return [(lf, int(j)) for j in sorted({i, *quarters})]


def _shell_part_fem(part, who, mesh, cfg, load_case, cases, zr, cavity) -> PartFEM:
    """핀 하중 + 손가락 접촉으로 평형인 껍데기 부품을 풀고 가장 불리한 자세의 결과를 준다.

    cases: 자세마다 (PIP 각, [(핀 이름, 중심, 구멍 반지름, {±1: 힘})], 설명), zr: 옆판 z 구간."""
    mat = load_case.material
    model = LinearElasticModel(mesh, mat.youngs_modulus_mpa, mat.poisson)
    facets = _cavity_facets(model, *cavity)
    surf = _facet_surface(model, facets)
    side_z = {+1: (zr[0] - 0.05, zr[1] + 0.05), -1: (-zr[1] - 0.05, -zr[0] + 0.05)}
    results = []
    for pip_deg, pins, note in cases:
        loads = [
            SurfaceLoad(hole_facets(model, center, r_hole, *side_z[s]), force[s], "bearing", tuple(center), f"{name} {'+' if s > 0 else '−'}z")
            for name, center, r_hole, force in pins
            for s in (+1, -1)
            if np.linalg.norm(force[s]) > 0.0
        ]
        # 구멍 지압의 합력은 구멍 중심을 지난다. 남는 합력·모멘트를 손가락이 받는다
        total = sum(ld.force for ld in loads)
        mz = sum(float(cross2(ld.center, ld.force[:2])) for ld in loads)
        cp = finger_pressure(surf, -total[:2], -mz)
        loads.append(SurfaceLoad(facets, -(cp.pressure * surf.area) @ surf.normal, "pressure", name="손가락 압력", pressure=cp.pressure))
        shear = np.array([cp.friction * surf.area.sum(), 0.0, 0.0])
        if np.linalg.norm(shear) > 0:
            loads.append(SurfaceLoad(facets, shear, "uniform", name="손가락 마찰"))
        res = model.solve(None, loads, free_body=True)
        notes = [
            note,
            f"{who} 접촉 압력 최대 {cp.pressure.max():.2f} MPa, 누르는 힘 합 {cp.pressure @ surf.area:.0f} N (강체 손가락·고른 피부 가정)",
        ]
        results.append(
            PartFEM(part, load_case, res, pip_deg, {ld.name: ld.force for ld in loads}, cfg.analysis.required_safety_factor,
                    notes, float(cp.pressure.max()))
        )
    worst = max(results, key=lambda p: p.result.max_von_mises)
    if len(results) > 1:
        worst.notes.append("자세별 최대 응력 " + ", ".join(f"PIP {p.pip_deg:.0f}° {p.result.max_von_mises:.1f} MPa" for p in results))
    return worst


def _pose_note(lf, i: int, contact: str, N: float, hinge: np.ndarray) -> str:
    how = "힌지 전담" if contact == "hinge" else f"잔존부 분담 {abs(N):.0f} N"
    return f"PIP {lf.pip_deg[i]:.0f}°, 커플러 {lf.coupler_force_n[i]:+.1f} N (+압축), PIP 힌지 {np.hypot(*hinge):.0f} N ({how})"


def ring_fem(
    design: ATypeDesign, cfg: ATypeConfig, load_case: LoadCase, mesh: TetMesh | None = None,
    pip_deg: float | None = None, contact: str = "shared",
) -> PartFEM:
    mesh = mesh or mesh_ring(design, cfg)
    L = layout(design, cfg)
    cases = []
    for lf, i in _shell_poses(design, cfg, load_case, pip_deg):
        N = stump_side_force(design, cfg, lf, i, contact)
        f_cu, f_rest = lf.coupler_force_n[i] * lf.coupler_dir_M[i], lf.tip_force_M[i] + np.array([0.0, N])
        pip = np.radians(float(lf.pip_deg[i]))
        sides = _side_forces(cfg, rotate(f_cu, -pip), rotate(f_rest, -pip))  # M → P
        pins = (
            ("A 핀", design.crank_pin, L.r_press, {s: -v[0] for s, v in sides.items()}),
            ("O2 핀", (0.0, 0.0), L.r_run, {s: v[1] for s, v in sides.items()}),
        )
        cases.append((float(lf.pip_deg[i]), pins, _pose_note(lf, i, contact, N, f_cu + f_rest)))
    cavity = (*L.ring_x, L.ring_inner, L.ring_inner)
    return _shell_part_fem("근위 링", "근위 손가락", mesh, cfg, load_case, cases, (L.z2, L.z2o), cavity)


def socket_fem(
    design: ATypeDesign, cfg: ATypeConfig, load_case: LoadCase, mesh: TetMesh | None = None,
    pip_deg: float | None = None, contact: str = "shared",
) -> PartFEM:
    mesh = mesh or mesh_socket(design, cfg)
    L = layout(design, cfg)
    cases = []
    for lf, i in _shell_poses(design, cfg, load_case, pip_deg):
        N = stump_side_force(design, cfg, lf, i, contact)
        f_cu, f_rest = lf.coupler_force_n[i] * lf.coupler_dir_M[i], lf.tip_force_M[i] + np.array([0.0, N])
        on_o4, on_o2 = _side_forces(cfg, f_cu, lf.tip_force_M[i]), _side_forces(cfg, f_cu, f_rest)
        pins = (
            ("O4 핀", tuple(design.dip_pivot), L.r_press, {s: v[1] for s, v in on_o4.items()}),
            ("O2 핀", (0.0, 0.0), L.r_press, {s: -v[1] for s, v in on_o2.items()}),
        )
        cases.append((float(lf.pip_deg[i]), pins, _pose_note(lf, i, contact, N, f_cu + f_rest)))
    return _shell_part_fem("중간 소켓", "잔존부", mesh, cfg, load_case, cases, (L.z1, L.z1o), _stump_cavity(cfg))


# 손가락 접촉까지 푸는 부품: 여러 자세를 푸므로, 자체 시험·기준값 비교는 pip_deg 로 자세 하나만 풀어 시간을 줄인다.
SHELL_PARTS = ("근위 링", "중간 소켓")

# 부품 이름 → (메쉬, 해석, 저장 파일 이름). 명령줄·창·기준값·자체 시험이 같이 쓴다.
FEM_PARTS = {
    "커플러": (mesh_coupler, coupler_fem, "coupler"),
    "끝마디": (mesh_distal, distal_fem, "distal"),
    "근위 링": (mesh_ring, ring_fem, "ring"),
    "중간 소켓": (mesh_socket, socket_fem, "socket"),
}
