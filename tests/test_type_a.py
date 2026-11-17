"""A형(PIP 구동) 운동학 검증: 부호 규약, 독립 기하 구현과의 대조, 강체 조건, 손계산."""

import dataclasses

import numpy as np
import pytest

from fpd.config import FingerDimensions, default_config
from fpd.kinematics.type_a import (
    ATypeDesign,
    dip_pivot_position,
    evaluate,
    simulate,
    tip_position_P,
)

FINGER = FingerDimensions()
O4 = (25.0, 0.0)


def rot(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def independent_dip(design: ATypeDesign, pip_deg, dip_ref_deg, pip_ref_deg):
    """프로이덴슈타인 식을 쓰지 않고 P 프레임에서 원 교차로 DIP 를 구한다 (연속성으로 해 선택)."""
    a_p = np.array(design.crank_pin)
    b_d = np.array(design.rocker_pin)
    o4_m = np.array(design.dip_pivot)
    b_len, c_len = design.coupler_length, np.hypot(*b_d)
    # 기준 자세의 B (P 프레임)
    tr = np.radians(pip_ref_deg)
    prev = rot(-tr) @ (o4_m + rot(-np.radians(dip_ref_deg)) @ b_d)
    out = []
    for p in np.radians(pip_deg):
        o4 = rot(-p) @ o4_m
        v = o4 - a_p
        L = np.hypot(*v)
        x = (b_len**2 - c_len**2 + L**2) / (2 * L)
        h2 = b_len**2 - x**2
        if h2 < 0:
            out.append(np.nan)
            continue
        u = v / L
        n = np.array([-u[1], u[0]])
        cands = [a_p + x * u + s * np.sqrt(h2) * n for s in (1, -1)]
        bp = min(cands, key=lambda q: np.hypot(*(q - prev)))
        prev = bp
        # ∠(B_P − O4_P) = ∠B_D − θ_PIP − θ_DIP
        th = np.arctan2(b_d[1], b_d[0]) - p - np.arctan2(*(bp - o4)[::-1])
        out.append(np.degrees((th + np.pi) % (2 * np.pi) - np.pi))
    return np.unwrap(np.radians(out)) * 180 / np.pi


# 최적화로 얻은 '밀기형' 설계 (손바닥쪽 크랭크, 손등쪽 로커)
PUSH = ATypeDesign.from_reference_pose((-1.95, -6.43), (-8.92, 3.33), O4, 0.0, 0.0)


def test_reference_pose_is_exact():
    for pip_ref, dip_ref in [(0.0, 0.0), (10.0, 4.0), (-5.0, 2.0)]:
        d = ATypeDesign.from_reference_pose((-3.0, -6.0), (-8.0, 3.5), O4, pip_ref, dip_ref)
        m = simulate(d, FINGER, [pip_ref])
        assert m.valid[0]
        assert m.dip_deg[0] == pytest.approx(dip_ref, abs=1e-9)


def test_push_design_flexes_dip_when_pip_flexes():
    """부호 규약: PIP 굽힘(+) → DIP 굽힘(+), 손끝은 손바닥(−y) 쪽으로."""
    m = simulate(PUSH, FINGER, np.linspace(0, 100, 101))
    assert np.all(m.valid)
    assert np.all(np.diff(m.dip_deg) > 0)
    assert 55 < m.dip_deg[-1] < 75  # 목표 2/3·100 = 66.7°
    assert m.tip_P[-1, 1] < m.tip_P[0, 1] - 25


def test_sign_by_physical_reasoning():
    """손계산 추론과 부호가 맞는지.

    밀기형: 크랭크 핀이 PIP 손바닥쪽 → PIP 굽힘 시 핀이 손끝 방향으로 이동 → 손등쪽 로커 핀을 밀어 DIP 굽힘(+).
    등쪽-등쪽: 크랭크 핀이 PIP 손등쪽 → 핀이 몸쪽으로 이동 → 손등쪽 로커 핀을 당겨 DIP 폄(−).
    """
    push = ATypeDesign.from_reference_pose((-4.0, -6.0), (-3.0, 5.0), O4, 0, 0)
    pull_dorsal = ATypeDesign.from_reference_pose((-8.0, 6.0), (-3.0, 5.0), O4, 0, 0)
    assert simulate(push, FINGER, [5.0]).dip_deg[0] > 0
    assert simulate(pull_dorsal, FINGER, [5.0]).dip_deg[0] < 0


@pytest.mark.parametrize(
    "crank,rocker",
    [((-1.95, -6.43), (-8.92, 3.33)), ((-6.0, 4.0), (-5.0, -6.0)), ((-2.0, -9.0), (-12.0, -1.0)), ((-10.0, 0.5), (3.0, 6.0))],
)
def test_matches_independent_circle_intersection(crank, rocker):
    d = ATypeDesign.from_reference_pose(crank, rocker, O4, 0.0, 0.0)
    pip = np.linspace(0, 100, 201)
    m = simulate(d, FINGER, pip)
    ref = independent_dip(d, pip, 0.0, 0.0)
    ok = m.valid & np.isfinite(ref)
    # 연속성으로 고른 해와 같은 조립 모드여야 하므로, 처음부터 조립 가능한 구간에서 비교
    first_bad = np.argmax(~ok) if not np.all(ok) else len(ok)
    assert first_bad > 0
    np.testing.assert_allclose(m.dip_deg[:first_bad], ref[:first_bad], atol=1e-8)


def test_rigid_body_constraints_hold():
    pip = np.linspace(0, 100, 51)
    m = simulate(PUSH, FINGER, pip)
    a_m, b_m = m.crank_pin_M, m.rocker_pin_M
    np.testing.assert_allclose(np.hypot(*(b_m - a_m).T), PUSH.coupler_length, rtol=1e-10)
    np.testing.assert_allclose(np.hypot(*(b_m - np.array(O4)).T), PUSH.c, rtol=1e-10)
    np.testing.assert_allclose(np.hypot(*a_m.T), PUSH.a, rtol=1e-10)
    # P 프레임에서 크랭크 핀은 움직이지 않는다 (근위 링에 고정)
    np.testing.assert_allclose(m.crank_pin_P, np.tile(PUSH.crank_pin, (len(pip), 1)))
    # 손끝은 DIP 힌지에서 항상 끝마디 길이만큼 떨어져 있다
    np.testing.assert_allclose(np.hypot(*(m.tip_P - m.dip_pivot_P).T), FINGER.distal_length, rtol=1e-10)
    # DIP 힌지는 PIP 중심에서 항상 d 만큼
    np.testing.assert_allclose(np.hypot(*m.dip_pivot_P.T), PUSH.d, rtol=1e-10)


def test_tip_position_hand_calc():
    # PIP 90°, DIP 90°: M 프레임 손끝 = (25, 0) + R(−90°)(21, 0) = (25, −21)
    #                   P 프레임 = R(−90°)(25, −21) = (−21, −25)
    t = tip_position_P(FINGER, O4, 90.0, 90.0)
    np.testing.assert_allclose(t, [-21.0, -25.0], atol=1e-12)
    # 편 자세: (25 + 21, 0)
    np.testing.assert_allclose(tip_position_P(FINGER, O4, 0.0, 0.0), [46.0, 0.0], atol=1e-12)
    # PIP 만 30° 굽힘, DIP 0: 길이 46 의 막대가 −30° 로
    np.testing.assert_allclose(
        tip_position_P(FINGER, O4, 30.0, 0.0), 46 * np.array([np.cos(-np.pi / 6), np.sin(-np.pi / 6)]), atol=1e-12
    )


def test_dip_rate_matches_finite_difference():
    pip = np.linspace(5, 95, 19)
    h = 1e-4
    m = simulate(PUSH, FINGER, pip)
    fd = (simulate(PUSH, FINGER, pip + h).dip_deg - simulate(PUSH, FINGER, pip - h).dip_deg) / (2 * h)
    np.testing.assert_allclose(m.dip_rate, fd, rtol=1e-6, atol=1e-7)


def test_evaluate_push_design_is_feasible_and_accurate():
    cfg = default_config()
    ev = evaluate(PUSH, cfg)
    # 최적해를 소수 둘째 자리로 반올림했으므로 외곽 경계에 0.01 mm 이하로 걸칠 수 있다
    assert all(v < 0.01 for v in ev.violations.values()), ev.violations
    assert ev.max_abs_error_deg < 2.0
    assert ev.min_transmission_deg >= 40.0 - 0.5
    assert ev.max_tip_error_mm < 1.0


def test_evaluate_detects_violations():
    cfg = default_config()
    # 크랭크가 너무 짧음 (3 mm < 6 mm)
    short = ATypeDesign.from_reference_pose((-1.0, -2.8), (-8.92, 3.33), O4, 0, 0)
    assert evaluate(short, cfg).violations["crank_length_mm"] > 2.9
    # 링크가 손가락 외곽(높이) 밖으로 크게 튀어나옴
    out = ATypeDesign.from_reference_pose((-2.0, -6.5), (-8.0, 20.0), O4, 0, 0)
    assert evaluate(out, cfg).violations["envelope_mm"] > 5
    # 조립 불가: 커플러가 너무 짧음
    bad = dataclasses.replace(PUSH, coupler_length=5.0)
    ev = evaluate(bad, cfg)
    assert ev.violations["assembly"] > 0 and not ev.feasible


def test_dip_pivot_moves_back_for_long_stump():
    pos, warn = dip_pivot_position(FINGER, 4.0)
    assert pos == (25.0, 0.0) and warn is None
    long_stump = dataclasses.replace(FINGER, stump_length=23.0)
    pos, warn = dip_pivot_position(long_stump, 4.0)
    assert pos == (27.0, 0.0) and "2.0 mm" in warn


def test_design_roundtrip_dict():
    d2 = ATypeDesign.from_dict(PUSH.to_dict())
    assert d2 == PUSH
