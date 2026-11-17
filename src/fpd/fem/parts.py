"""A형 부품별 FEM 설정: 커플러, 끝마디.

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

한계 (부정적 의견)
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
from ..statics.type_a import link_forces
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


def worst_pose(design: ATypeDesign, cfg: ATypeConfig, load_case: LoadCase):
    pip = np.linspace(cfg.motion.pip_min_deg, cfg.motion.pip_max_deg, 101)
    lf = link_forces(design, cfg, pip, load_case.tip_force_n)
    i = int(np.nanargmax(np.where(np.isfinite(lf.coupler_force_n), np.abs(lf.coupler_force_n), -np.inf)))
    return lf, i


def mesh_coupler(design: ATypeDesign, cfg: ATypeConfig) -> TetMesh:
    from ..cad.type_a import coupler_link

    a = cfg.analysis
    r = cfg.parts.pin_diameter_mm / 2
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
    r = cfg.parts.pin_diameter_mm / 2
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
    r = L.r_pin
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
    o4_holes = {s: hole_facets(model, (0.0, 0.0), r, *side_z[s]) for s in (+1, -1)}
    b_force = {}
    for s in (+1, -1):
        b_force[s] = np.array([*(f_cu * b_share[s]), 0.0])
        if b_share[s] == 0.0:
            continue
        fb = hole_facets(model, design.rocker_pin, r, *side_z[s])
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
