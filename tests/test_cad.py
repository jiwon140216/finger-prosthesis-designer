"""3D 모델 · 부품 FEM 검사 (CadQuery / Gmsh 가 있을 때만)."""

import numpy as np
import pytest

cq = pytest.importorskip("cadquery")
pytest.importorskip("gmsh")

from fpd.cad.layout import layout  # noqa: E402
from fpd.cad.type_a import build_model, export_assembly_step, export_parts, frame_matrices, interference_check, posed_shapes  # noqa: E402
from fpd.config import default_config  # noqa: E402
from fpd.kinematics.type_a import ATypeDesign, simulate  # noqa: E402
from fpd.statics.materials import LOAD_CASE_BY_KEY  # noqa: E402
from fpd.statics.type_a import strength_checks  # noqa: E402

D = ATypeDesign.from_reference_pose((-1.95, -6.43), (-8.92, 3.33), (25.0, 0.0), 0.0, 0.0)
CFG = default_config()


@pytest.fixture(scope="module")
def model():
    return build_model(D, CFG)


def test_parts_are_valid_solids(model):
    assert all(model.check_valid().values())
    vols = model.volumes_mm3()
    assert all(v > 50 for v in vols.values()), vols
    # 커플러 부피 = 슬롯 면적 × 두께 − 구멍 2개
    p = CFG.parts
    w, t, b, r = p.link_width_mm, p.link_thickness_mm, D.coupler_length, p.pin_diameter_mm / 2
    expected = (b * w + np.pi * (w / 2) ** 2 - 2 * np.pi * r**2) * t
    assert vols["커플러 +z"] == pytest.approx(expected, rel=1e-3)


def _ring_intact(shape, center, z, L):
    """핀 구멍 둘레(보스) 가 한 바퀴 다 살아 있어야 한다 (관절 쐐기에 잘린 버그의 회귀 시험)."""
    rr = 0.5 * (L.r_pin + L.r_boss)
    for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        p = cq.Vector(center[0] + rr * np.cos(a), center[1] + rr * np.sin(a), z)
        assert shape.isInside(p), (center, z, np.degrees(a))
    assert not shape.isInside(cq.Vector(center[0], center[1], z))  # 구멍은 비어 있음


def test_pin_bosses_are_complete(model):
    L = model.layout
    zm1, zm2 = (L.z1 + L.z1o) / 2, (L.z2 + L.z2o) / 2
    ring, mid, dist = (model.parts[k][0] for k in ("근위 링", "중간 소켓", "끝마디"))
    for s in (1, -1):
        _ring_intact(ring, (0.0, 0.0), s * zm2, L)
        _ring_intact(ring, D.crank_pin, s * zm2, L)
        _ring_intact(mid, (0.0, 0.0), s * zm1, L)
        _ring_intact(mid, D.dip_pivot, s * zm1, L)
        _ring_intact(dist, (0.0, 0.0), s * zm2, L)
        _ring_intact(dist, D.rocker_pin, s * zm2, L)


def test_pose_transform_puts_pins_where_kinematics_says(model):
    pip = 60.0
    mats = frame_matrices(D, CFG, pip)
    m = simulate(D, CFG.finger, np.array([pip]))
    b_d = np.array([*D.rocker_pin, 0.0, 1.0])
    assert np.allclose((mats["D"] @ b_d)[:2], m.rocker_pin_P[0], atol=1e-9)
    o4 = np.array([*D.dip_pivot, 0.0, 1.0])
    assert np.allclose((mats["M"] @ o4)[:2], m.dip_pivot_P[0], atol=1e-9)
    # 커플러 프레임의 (b, 0) 은 B 와 일치
    assert np.allclose((mats["C"] @ np.array([D.coupler_length, 0, 0, 1.0]))[:2], m.rocker_pin_P[0], atol=1e-9)
    shapes = posed_shapes(model, pip)
    assert set(shapes) == set(model.parts)


def test_no_interference_in_working_range(model):
    """0~80° 에서는 부품끼리 겹치지 않는다. (100° 근처 근위 링-소켓 접촉은 보고서에 경고)"""
    hits = interference_check(model, np.linspace(0, 80, 5))
    assert hits == [], hits


def test_export_files(model, tmp_path):
    files = export_parts(model, tmp_path, "stl")
    assert len(files) == 4 and all(f.stat().st_size > 1000 for f in files)
    txt = files[0].read_bytes()[:5]
    assert txt in (b"solid", txt)  # ASCII 또는 이진 STL
    step = export_assembly_step(model, tmp_path / "assembly.step")
    assert step.stat().st_size > 10_000


def test_layout_widths_are_reported():
    L = layout(D, CFG)
    assert L.z1 < L.z1o < L.z2 < L.z2o < L.z3 < L.z3o
    assert L.total_width > CFG.finger.pip_width  # 옆판·커플러 때문에 손가락보다 넓다 (보고서에 명시)


def test_coupler_fem_matches_statics():
    from fpd.fem.parts import coupler_fem

    lc = LOAD_CASE_BY_KEY["work"]
    r = coupler_fem(D, CFG, lc)
    st = strength_checks(D, CFG, lc)
    P = st.max_coupler_force_n / CFG.parts.link_sides
    p = CFG.parts
    mid = (r.result.points[:, 0] > 0.4 * D.coupler_length) & (r.result.points[:, 0] < 0.6 * D.coupler_length)
    assert r.result.von_mises[mid].mean() == pytest.approx(P / (p.link_width_mm * p.link_thickness_mm), rel=0.03)
    assert r.result.residual_reaction_ratio < 1e-6
    net = P / ((p.link_width_mm - p.pin_diameter_mm) * p.link_thickness_mm)
    assert 2.0 < r.result.max_von_mises / net < 4.0  # 핀 하중 구멍 응력집중 (문헌 대략 2.5~3.5)


@pytest.mark.slow
def test_distal_fem_is_balanced():
    from fpd.fem.parts import distal_fem

    r = distal_fem(D, CFG, LOAD_CASE_BY_KEY["functional"])
    assert r.result.load_imbalance < 0.01
    assert r.result.residual_reaction_ratio < 1e-6
    assert np.isfinite(r.result.max_von_mises) and r.result.max_von_mises > 0


@pytest.mark.slow
def test_distal_fem_single_coupler_puts_load_on_one_lug():
    """Codex 리뷰: 커플러가 한쪽(link_sides=1)이면 +z 귀가 커플러 힘을 다 받고, 모멘트까지 평형이어야 한다."""
    import dataclasses

    from fpd.fem.parts import distal_fem

    coarse = dataclasses.replace(CFG.analysis, fem_mesh_size_mm=3.0, fem_hole_mesh_size_mm=0.6)
    one = dataclasses.replace(CFG, parts=dataclasses.replace(CFG.parts, link_sides=1), analysis=coarse).validate()
    r = distal_fem(D, one, LOAD_CASE_BY_KEY["functional"])
    assert "B 핀 −z" not in r.loads and "B 핀 +z" in r.loads
    assert np.linalg.norm(r.loads["O4 핀 +z"]) > 2 * np.linalg.norm(r.loads["O4 핀 −z"])
    total = sum(r.loads.values())
    assert np.linalg.norm(total) < 1e-9 * max(np.linalg.norm(v) for v in r.loads.values())
    assert r.result.load_imbalance < 0.01  # 힘·모멘트 모두
    assert r.result.residual_reaction_ratio < 1e-6
