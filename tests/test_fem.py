"""FEM 검증: 해석해(보 이론, 균일 인장, 구멍 응력집중)와 비교, 수렴, 평형."""

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")

from fpd.fem.mesh import TetMesh  # noqa: E402
from fpd.fem.solver import LinearElasticModel, SurfaceLoad  # noqa: E402

E, NU = 2300.0, 0.35


def _beam(n: int, L=40.0, h=4.0, t=4.0) -> TetMesh:
    m = skfem.MeshTet.init_tensor(np.linspace(0, L, 10 * n + 1), np.linspace(-h / 2, h / 2, n + 1), np.linspace(-t / 2, t / 2, n + 1))
    return TetMesh(m.p.T.copy(), m.t.T.copy())


def _cantilever(n, L=40.0, h=4.0, t=4.0, P=10.0, solver="auto"):
    mdl = LinearElasticModel(_beam(n, L, h, t), E, NU)
    fixed = mdl.boundary_facets(lambda x: np.isclose(x[0], 0.0))
    end = mdl.boundary_facets(lambda x: np.isclose(x[0], L))
    r = mdl.solve(fixed, [SurfaceLoad(end, np.array([0.0, -P, 0.0]), "uniform")], solver=solver)
    tip = -r.displacement[np.isclose(r.points[:, 0], L)][:, 1].mean()
    return r, tip


def test_cantilever_matches_timoshenko_and_converges():
    L, h, t, P = 40.0, 4.0, 4.0, 10.0
    I = t * h**3 / 12
    G = E / (2 * (1 + NU))
    exact = P * L**3 / (3 * E * I) + P * L / ((5 / 6) * G * h * t)  # 티모셴코 보
    tips = []
    for n in (2, 4):
        r, tip = _cantilever(n, L, h, t, P)
        tips.append(tip)
        assert r.equilibrium_error < 1e-8  # 반력 = −하중
    assert abs(tips[-1] - exact) / exact < 0.015  # 고정면 푸아송 구속 때문에 약 1% 단단함
    assert abs(tips[1] - exact) < abs(tips[0] - exact)  # 메쉬를 줄이면 해석해에 가까워짐


def test_cantilever_bending_stress_mid_span():
    """중간 지점 윗면 σ ≈ M c / I (보 이론). 폰 미세스 ≈ |σ_xx| (표면, 단축 응력)."""
    L, h, t, P = 40.0, 4.0, 4.0, 10.0
    r, _ = _cantilever(4, L, h, t, P)
    I = t * h**3 / 12
    expected = P * (L / 2) * (h / 2) / I
    sel = np.isclose(r.points[:, 0], L / 2) & np.isclose(r.points[:, 1], h / 2) & (np.abs(r.points[:, 2]) < t / 4)
    assert r.von_mises[sel].mean() == pytest.approx(expected, rel=0.04)


def test_direct_and_amg_solvers_agree():
    _, a = _cantilever(2, solver="direct")
    _, b = _cantilever(2, solver="amg")
    assert a == pytest.approx(b, rel=1e-6)


def test_uniform_tension_is_exact():
    L, h, t, P = 20.0, 4.0, 2.0, 80.0
    mdl = LinearElasticModel(_beam(2, L, h, t), E, NU)
    left = mdl.boundary_facets(lambda x: np.isclose(x[0], 0.0))
    right = mdl.boundary_facets(lambda x: np.isclose(x[0], L))
    F = np.array([P, 0.0, 0.0])
    r = mdl.solve(None, [SurfaceLoad(right, F, "uniform"), SurfaceLoad(left, -F, "uniform")], free_body=True)
    sigma = P / (h * t)
    np.testing.assert_allclose(r.von_mises, sigma, rtol=1e-6)
    # 늘어난 길이 = σL/E. 3-2-1 구속이 푸아송 수축 때문에 작은 강체 회전을 섞으므로 양 끝면 평균으로 본다
    ux = r.displacement[:, 0]
    du = ux[np.isclose(r.points[:, 0], L)].mean() - ux[np.isclose(r.points[:, 0], 0.0)].mean()
    assert du == pytest.approx(sigma * L / E, rel=1e-6)
    assert r.residual_reaction_ratio < 1e-9


def test_plate_with_hole_matches_heywood():
    """Gmsh 경로 + 응력집중: 유한 폭 판 구멍 Kt_net = 2 + (1 − d/W)³ (Heywood)."""
    cq = pytest.importorskip("cadquery")
    from fpd.fem.mesh import Refinement, mesh_occ_shape

    W, Lp, t, d, P = 20.0, 60.0, 2.0, 4.0, 100.0
    shape = cq.Workplane("XY").box(Lp, W, t).faces(">Z").workplane().hole(d).val()
    mesh = mesh_occ_shape(shape, 2.0, (Refinement((0.0, 0.0), d, 0.25),))
    mdl = LinearElasticModel(mesh, E, NU)
    right = mdl.boundary_facets(lambda x: np.isclose(x[0], Lp / 2))
    left = mdl.boundary_facets(lambda x: np.isclose(x[0], -Lp / 2))
    F = np.array([P, 0.0, 0.0])
    r = mdl.solve(None, [SurfaceLoad(right, F, "uniform"), SurfaceLoad(left, -F, "uniform")], free_body=True)
    kt = r.max_von_mises / (P / ((W - d) * t))
    assert kt == pytest.approx(2 + (1 - d / W) ** 3, rel=0.06)
    # 구멍에서 먼 곳은 공칭 응력
    far = np.abs(r.points[:, 0]) > Lp / 2 - 5
    assert np.median(r.von_mises[far]) == pytest.approx(P / (W * t), rel=0.02)


def test_mesh_volume_matches_cad():
    cq = pytest.importorskip("cadquery")
    from fpd.fem.mesh import mesh_occ_shape

    shape = cq.Workplane("XY").box(10, 6, 3).faces(">Z").workplane().hole(2.0).val()
    m = mesh_occ_shape(shape, 0.8)
    p, t = m.points, m.tets
    vol = np.abs(np.einsum("ij,ij->i", p[t[:, 1]] - p[t[:, 0]], np.cross(p[t[:, 2]] - p[t[:, 0]], p[t[:, 3]] - p[t[:, 0]]))).sum() / 6
    assert vol == pytest.approx(shape.Volume(), rel=0.01)


def test_moment_imbalance_is_rejected():
    """Codex 리뷰: 합력은 0 이지만 합모멘트가 남는 하중(짝힘)을 관성 경감이 조용히 가리면 안 된다."""
    L, h, t = 20.0, 4.0, 4.0
    mdl = LinearElasticModel(_beam(2, L, h, t), E, NU)
    left = mdl.boundary_facets(lambda x: np.isclose(x[0], 0.0))
    right = mdl.boundary_facets(lambda x: np.isclose(x[0], L))
    couple = [SurfaceLoad(left, np.array([0.0, 50.0, 0.0])), SurfaceLoad(right, np.array([0.0, -50.0, 0.0]))]  # 합력 0, 짝힘 1 N·m
    with pytest.raises(RuntimeError, match="모멘트 불평형"):
        mdl.solve(None, couple, free_body=True)
    # 평형인 하중(양끝 인장)은 통과하고 불평형이 0 에 가깝다
    ok = mdl.solve(None, [SurfaceLoad(left, np.array([-50.0, 0.0, 0.0])), SurfaceLoad(right, np.array([50.0, 0.0, 0.0]))], free_body=True)
    assert ok.load_imbalance < 1e-9


def test_facet_normals_point_outward():
    """Codex 리뷰: 면 법선은 메쉬 꼭짓점 번호와 상관없이 바깥 방향이어야 한다 (손끝 패드 선택에 씀)."""
    from fpd.fem.parts import _facet_normals

    L, h, t = 20.0, 4.0, 4.0
    mdl = LinearElasticModel(_beam(2, L, h, t), E, NU)
    f = mdl.mesh.boundary_facets()
    n = _facet_normals(mdl, f)
    c = mdl.mesh.p[:, mdl.mesh.facets[:, f]].mean(axis=1).T
    centre = np.array([L / 2, 0.0, 0.0])
    assert np.all(np.einsum("ij,ij->i", n, c - centre) > 0)
    bottom = mdl.boundary_facets(lambda x: np.isclose(x[1], -h / 2))
    assert np.allclose(_facet_normals(mdl, bottom), [0.0, -1.0, 0.0])
