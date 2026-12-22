"""근위 링·중간 소켓 FEM: 손가락 접촉 압력(해석해), 압력 하중(라메), 하중 평형, 메쉬 수렴, 풀이법."""

import dataclasses

import numpy as np
import pytest

pytest.importorskip("skfem")
cq = pytest.importorskip("cadquery")
pytest.importorskip("gmsh")

from fpd.cad.layout import layout  # noqa: E402
from fpd.cad.type_a import middle_socket  # noqa: E402
from fpd.config import default_config  # noqa: E402
from fpd.fem import parts as F  # noqa: E402
from fpd.fem.mesh import mesh_occ_shape  # noqa: E402
from fpd.fem.solver import LinearElasticModel, SurfaceLoad  # noqa: E402
from fpd.geometry import rotate  # noqa: E402
from fpd.kinematics.type_a import ATypeDesign  # noqa: E402
from fpd.statics.materials import LOAD_CASE_BY_KEY  # noqa: E402
from fpd.statics.type_a import cross2, link_forces  # noqa: E402

D = ATypeDesign.from_reference_pose((-1.95, -6.43), (-8.92, 3.33), (25.0, 0.0), 0.0, 0.0)
CFG = default_config()
COARSE = dataclasses.replace(CFG, analysis=dataclasses.replace(CFG.analysis, fem_mesh_size_mm=3.0, fem_hole_mesh_size_mm=1.0))
WORK, FUNC = LOAD_CASE_BY_KEY["work"], LOAD_CASE_BY_KEY["functional"]


@pytest.fixture(scope="module")
def ring_mesh():
    return F.mesh_ring(D, COARSE)


@pytest.fixture(scope="module")
def socket_mesh():
    return F.mesh_socket(D, COARSE)


def _tube(r=5.0, L=12.0, nx=60, nt=180):
    """반지름 r, 길이 L 인 원통 벽 (x 축, 가운데가 원점)."""
    x = (np.arange(nx) + 0.5) * L / nx - L / 2
    t = (np.arange(nt) + 0.5) * 2 * np.pi / nt
    x, t = (v.ravel() for v in np.meshgrid(x, t, indexing="ij"))
    radial = np.stack([np.zeros_like(t), np.cos(t), np.sin(t)], axis=1)
    c = r * radial
    c[:, 0] = x
    return F.ContactSurface(c, -radial, np.full(len(x), L / nx * 2 * np.pi * r / nt))


def test_finger_pressure_matches_closed_form():
    r, L = 5.0, 12.0
    s = _tube(r, L)
    # 옆으로 미는 힘: p = p0 cosθ (반원) → p0 = 2F/(π r L)
    assert F.finger_pressure(s, (0.0, 100.0), 0.0).pressure.max() == pytest.approx(2 * 100.0 / (np.pi * r * L), rel=2e-3)
    # 순수 짝힘: p = p1·|2x/L|·|cosθ| (앞뒤 반대쪽) → p1 = 12M/(π r L²). 격자 중심이라 끝값은 (1 − 1/nx) 배
    p1 = F.finger_pressure(s, (0.0, 0.0), 1000.0).pressure.max()
    assert p1 == pytest.approx(12 * 1000.0 / (np.pi * r * L**2) * (1 - 1 / 60), rel=2e-3)


def test_finger_pressure_only_pushes_and_balances():
    s = _tube()
    for fx, fy, mz in ((30.0, -80.0, 900.0), (0.0, 50.0, -2000.0), (-10.0, 0.0, 0.0)):
        cp = F.finger_pressure(s, (fx, fy), mz)
        assert cp.pressure.min() >= 0.0
        t = -cp.pressure[:, None] * s.normal
        t[:, 0] += cp.friction
        f = s.area @ t
        m = s.area @ (s.center[:, 0] * t[:, 1] - s.center[:, 1] * t[:, 0])
        np.testing.assert_allclose([f[0], f[1], m], [fx, fy, mz], atol=1e-6)


def test_pressure_load_matches_lame_cylinder():
    """안쪽 압력을 받는 두꺼운 원통: 안쪽 폰 미세스 (끝면 자유 → σ_z = 0)."""
    ri, ro, p = 5.0, 7.0, 3.0
    shape = cq.Workplane("XY").circle(ro).circle(ri).extrude(6.0).val()
    mdl = LinearElasticModel(mesh_occ_shape(shape, 0.8), 2300.0, 0.35)
    inner = F.hole_facets(mdl, (0.0, 0.0), ri)
    r = mdl.solve(None, [SurfaceLoad(inner, np.zeros(3), "pressure", pressure=np.full(len(inner), p))], free_body=True)
    hoop, rad = p * (ro**2 + ri**2) / (ro**2 - ri**2), -p
    expected = np.sqrt(hoop**2 - hoop * rad + rad**2)
    sel = np.isclose(np.hypot(r.points[:, 0], r.points[:, 1]), ri, atol=1e-6) & (np.abs(r.points[:, 2] - 3.0) < 1.5)
    assert r.von_mises[sel].mean() == pytest.approx(expected, rel=0.03)


def test_free_body_displacement_does_not_depend_on_support_points(monkeypatch):
    """구속점은 메쉬 번호(OS 마다 다름)에 따라 바뀐다. 변위와 응력은 그래도 같아야 한다 (Windows 기준값 비교 실패의 회귀 시험)."""
    shape = cq.Workplane("XY").box(20, 6, 2).faces(">Z").workplane().hole(2.0).val()
    mdl = LinearElasticModel(mesh_occ_shape(shape, 1.5), 2300.0, 0.35)
    f = np.array([40.0, 0.0, 0.0])
    ends = [SurfaceLoad(mdl.boundary_facets(lambda x, s=s: np.isclose(x[0], 10.0 * s)), s * f) for s in (1, -1)]
    a = mdl.solve(None, ends, free_body=True)
    nd = mdl.basis.nodal_dofs
    near = lambda q: int(np.argmin(np.linalg.norm(mdl.mesh.p.T - q, axis=1)))  # noqa: E731
    i, j, k = near([-3, -3, -1]), near([3, -3, 1]), near([0, 3, -1])
    monkeypatch.setattr(mdl, "_three_two_one", lambda: np.array([*nd[:, i], *nd[1:, j], nd[2, k]]))
    b = mdl.solve(None, ends, free_body=True)
    np.testing.assert_allclose(b.displacement, a.displacement, atol=1e-6 * a.max_displacement)
    assert b.max_von_mises == pytest.approx(a.max_von_mises, rel=1e-6)


def test_socket_has_no_sliver_faces():
    """옆판 안쪽 면에 1 µm 단차가 있으면 찌그러진 요소가 생겨 풀이가 느려진다 (회귀 시험)."""
    s = middle_socket(D, CFG)
    assert s.isValid() and len(s.Solids()) == 1
    assert min(e.Length() for e in s.Edges()) > 0.01


def test_analytic_contact_surfaces_match_cad(ring_mesh, socket_mesh):
    ring, socket = F.contact_surfaces(D, CFG)
    L = layout(D, CFG)
    for surf, mesh, cav in ((ring, ring_mesh, (*L.ring_x, L.ring_inner, L.ring_inner)), (socket, socket_mesh, F._stump_cavity(CFG))):
        mdl = LinearElasticModel(mesh, 1.0, 0.3)
        assert surf.area.sum() == pytest.approx(mdl.facet_area(F._cavity_facets(mdl, *cav)), rel=0.05)


def test_stump_share_minimises_energy_and_keeps_torque():
    lf = link_forces(D, CFG, [0.0, 50.0, 100.0], 50.0)
    ring, socket = F.contact_surfaces(D, CFG)
    for i in range(3):
        N = F.stump_side_force(D, CFG, lf, i)
        f_cu = lf.coupler_force_n[i] * lf.coupler_dir_M[i]
        hinge = f_cu + lf.tip_force_M[i]
        m_socket = -float(cross2(D.dip_pivot, hinge))
        assert m_socket == pytest.approx(lf.pip_torque_nmm[i], rel=1e-9)  # 잔존부 짝힘 = 사용자 PIP 토크
        pip = np.radians(lf.pip_deg[i])

        def energy(n):
            on_ring = rotate(f_cu, -pip) - rotate(hinge + np.array([0.0, n]), -pip)
            m_ring = float(cross2(D.crank_pin, rotate(f_cu, -pip)))
            return F.finger_pressure(socket, (0, n), m_socket).energy(socket) + F.finger_pressure(ring, on_ring, m_ring).energy(ring)

        assert energy(N) <= min(energy(N - 5.0), energy(N + 5.0), energy(0.0))
    assert F.stump_side_force(D, CFG, lf, 0, "hinge") == 0.0


def _check_balance(r):
    total = sum(r.loads.values())
    assert np.linalg.norm(total[:2]) < 1e-6 * max(np.linalg.norm(v) for v in r.loads.values())
    assert r.result.load_imbalance < 0.01  # 힘·모멘트 모두, 메쉬 위에서 적분한 값
    assert r.result.residual_reaction_ratio < 1e-6


@pytest.mark.parametrize("sides", (2, 1))
@pytest.mark.parametrize("contact", F.CONTACT_MODES)
def test_ring_fem_is_balanced(ring_mesh, contact, sides):
    cfg = dataclasses.replace(COARSE, parts=dataclasses.replace(COARSE.parts, link_sides=sides))
    r = F.ring_fem(D, cfg, FUNC, ring_mesh, pip_deg=50.0, contact=contact)
    _check_balance(r)
    assert ("A 핀 −z" in r.loads) == (sides == 2)


@pytest.mark.slow
@pytest.mark.parametrize("contact", F.CONTACT_MODES)
def test_socket_fem_is_balanced(socket_mesh, contact):
    r = F.socket_fem(D, COARSE, FUNC, socket_mesh, pip_deg=50.0, contact=contact)
    _check_balance(r)
    if contact == "hinge":  # 정역학 표의 힌지 힘과 같다
        hinge = link_forces(D, CFG, [50.0], 20.0).pip_hinge_force_n[0]
        assert np.linalg.norm(r.loads["O2 핀 +z"] + r.loads["O2 핀 −z"]) == pytest.approx(hinge, rel=1e-9)


def test_ring_hole_stress_vs_nominal(ring_mesh):
    """O2 구멍 가장자리 최대 응력 / 공칭 지압 P/(d·t): 핀 하중 구멍의 응력집중 범위 안."""
    r = F.ring_fem(D, COARSE, WORK, ring_mesh, pip_deg=0.0, contact="hinge")
    P = np.linalg.norm(r.loads["O2 핀 +z"])
    p, q = CFG.parts, r.result
    c = q.points[q.tets].mean(axis=1)
    near = (np.hypot(c[:, 0], c[:, 1]) < p.pin_diameter_mm / 2 + 1.0) & (c[:, 2] > layout(D, CFG).z2)
    assert 0.8 < q.von_mises_elem_max[near].max() / (P / (p.pin_diameter_mm * p.plate_thickness_mm)) < 3.0


def test_worst_pose_is_reported(ring_mesh):
    """커플러 힘이 최대인 자세(0°)보다 굽힌 자세에서 링 응력이 크다 → 여러 자세를 풀어 최악을 골라야 한다."""
    r = F.ring_fem(D, COARSE, WORK, ring_mesh)
    at0 = F.ring_fem(D, COARSE, WORK, ring_mesh, pip_deg=0.0)
    assert r.result.max_von_mises > at0.result.max_von_mises and r.pip_deg > 0


@pytest.mark.slow
def test_ring_mesh_convergence(ring_mesh):
    """껍데기 요소를 1.07 → 0.8 mm 로 줄여도 최대 응력이 10% 안에서만 바뀐다."""
    fine = dataclasses.replace(CFG, analysis=dataclasses.replace(CFG.analysis, fem_mesh_size_mm=0.8, fem_hole_mesh_size_mm=0.6))
    a = F.ring_fem(D, COARSE, WORK, ring_mesh, pip_deg=50.0).result
    b = F.ring_fem(D, fine, WORK, pip_deg=50.0).result
    assert b.n_dofs > 1.3 * a.n_dofs
    assert a.max_von_mises == pytest.approx(b.max_von_mises, rel=0.10)


def test_p_multigrid_agrees_with_other_solvers():
    shape = cq.Workplane("XY").box(20, 6, 2).faces(">Z").workplane().hole(2.0).val()
    mdl = LinearElasticModel(mesh_occ_shape(shape, 1.0), 2300.0, 0.35)
    fixed = mdl.boundary_facets(lambda x: np.isclose(x[0], -10.0))
    end = mdl.boundary_facets(lambda x: np.isclose(x[0], 10.0))
    u = {}
    for s in ("direct", "pmg", "amg"):
        for F_end in ([0.0, 1.0, 3.0], [5.0, 0.0, 0.0]):  # 두 번째 하중은 저장해 둔 전처리기를 다시 쓴다
            u[s] = mdl.solve(fixed, [SurfaceLoad(end, np.array(F_end))], solver=s).displacement
    np.testing.assert_allclose(u["pmg"], u["direct"], atol=1e-6 * np.abs(u["direct"]).max())
    np.testing.assert_allclose(u["amg"], u["direct"], atol=1e-6 * np.abs(u["direct"]).max())
