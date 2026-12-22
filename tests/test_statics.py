"""정역학 검증: 가상일 원리, 평형, 손계산."""

import dataclasses

import numpy as np
import pytest

from fpd.config import config_from_dict, default_config
from fpd.geometry import rotate
from fpd.kinematics.type_a import ATypeDesign, simulate
from fpd.statics.materials import LOAD_CASE_BY_KEY, LOAD_CASES, MATERIALS
from fpd.statics.type_a import cross2, link_forces, strength_checks, virtual_work_pip_torque

O4 = (25.0, 0.0)
PUSH = ATypeDesign.from_reference_pose((-1.95, -6.43), (-8.92, 3.33), O4, 0.0, 0.0)
PIP = np.linspace(0, 100, 41)


@pytest.mark.parametrize("angle", [0.0, 25.0, -30.0])
def test_free_body_torque_equals_virtual_work(angle):
    """자유물체도의 PIP 토크 = 가상일 τ = F·dT/dθ (완전히 다른 두 방법)."""
    cfg = config_from_dict({"analysis": {"tip_force_angle_deg": angle}})
    lf = link_forces(PUSH, cfg, PIP, 50.0)
    vw = virtual_work_pip_torque(PUSH, cfg, PIP, 50.0)
    assert np.all(lf.valid)
    np.testing.assert_allclose(lf.pip_torque_nmm, vw, rtol=1e-6, atol=1e-6)


def test_distal_segment_is_in_equilibrium():
    cfg = default_config()
    lf = link_forces(PUSH, cfg, PIP, 20.0)
    o4 = np.array(O4)
    fcu = lf.coupler_force_n[:, None] * lf.coupler_dir_M
    force_sum = lf.tip_force_M + fcu + lf.dip_pin_force_M
    moment = cross2(lf.tip_point_M - o4, lf.tip_force_M) + cross2(lf.rocker_pin_M - o4, fcu)
    np.testing.assert_allclose(force_sum, 0.0, atol=1e-9)
    np.testing.assert_allclose(moment, 0.0, atol=1e-8)


def test_coupler_force_hand_calc_with_transmission_angle():
    """α=0 이면 |f_c| = F·D18 / (c·sin μ) (μ 는 운동학 모듈이 따로 계산한 전달각)."""
    cfg = default_config()
    F = 50.0
    lf = link_forces(PUSH, cfg, PIP, F)
    m = simulate(PUSH, cfg.finger, PIP)
    expected = F * cfg.finger.distal_length / (PUSH.c * np.sin(np.radians(m.transmission_deg)))
    np.testing.assert_allclose(np.abs(lf.coupler_force_n), expected, rtol=1e-9)
    # 이전 단계에서 보고한 값: 50 N 에서 커플러 약 146 N (손바닥 쪽 펴진 자세)
    assert np.abs(lf.coupler_force_n[0]) == pytest.approx(146.3, abs=0.2)


def test_forces_scale_linearly():
    cfg = default_config()
    a = link_forces(PUSH, cfg, PIP, 10.0)
    b = link_forces(PUSH, cfg, PIP, 30.0)
    np.testing.assert_allclose(3 * a.coupler_force_n, b.coupler_force_n)
    np.testing.assert_allclose(3 * a.pip_torque_nmm, b.pip_torque_nmm)


def test_tip_force_direction_is_dorsal_normal_to_distal_axis():
    cfg = default_config()
    lf = link_forces(PUSH, cfg, PIP, 1.0)
    dip = np.radians(lf.dip_deg)
    axis = rotate(np.broadcast_to(np.array([1.0, 0.0]), (len(PIP), 2)), -dip)
    np.testing.assert_allclose(np.sum(axis * lf.tip_force_M, axis=1), 0.0, atol=1e-12)
    assert lf.tip_force_M[0, 1] > 0  # 펴진 자세에서 손등(+y) 쪽


def test_strength_items_hand_calc():
    cfg = default_config()
    lc = LOAD_CASE_BY_KEY["work"]
    r = strength_checks(PUSH, cfg, lc)
    p = cfg.parts
    P = r.max_coupler_force_n / p.link_sides
    by = {(i.part, i.mode): i for i in r.items}
    assert by[("커플러", "구멍 지압")].value == pytest.approx(P / (p.pin_diameter_mm * p.link_thickness_mm))
    assert by[("커플러", "구멍 순단면 인장")].value == pytest.approx(
        P / ((p.link_width_mm - p.running_hole_mm) * p.link_thickness_mm)
    )
    assert by[("핀 A·B (스테인리스)", "전단")].value == pytest.approx(4 * P / (np.pi * p.pin_diameter_mm**2))
    # 좌굴: π² E I / L²,  I = w t³ / 12 (t < w 이므로 두께 방향이 약축)
    buck = by[("커플러", "좌굴 (압축)")]
    I = p.link_width_mm * p.link_thickness_mm**3 / 12
    assert buck.allowable == pytest.approx(np.pi**2 * lc.material.youngs_modulus_mpa * I / PUSH.coupler_length**2)
    assert buck.value == pytest.approx(P)
    assert r.max_coupler_compression  # 이 밀기형 설계는 집기 하중에서 커플러가 압축
    assert r.critical.safety_factor == pytest.approx(r.min_safety_factor)


def test_thicker_link_raises_buckling_safety():
    base = config_from_dict({})
    thick = dataclasses.replace(base, parts=dataclasses.replace(base.parts, link_thickness_mm=3.0))
    lc = LOAD_CASE_BY_KEY["work"]
    sf = lambda cfg: next(i for i in strength_checks(PUSH, cfg, lc).items if i.mode.startswith("좌굴")).safety_factor
    assert sf(thick) == pytest.approx(sf(base) * 1.5**3, rel=1e-9)


def test_materials_and_load_cases():
    assert [c.tip_force_n for c in LOAD_CASES] == [20.0, 50.0]
    for m in MATERIALS.values():
        assert m.youngs_modulus_mpa > 0 and 0 < m.poisson < 0.5 and m.strength_mpa > 0
        assert 0 < m.z_strength_factor <= 1
