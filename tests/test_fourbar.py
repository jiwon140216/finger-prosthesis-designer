"""4절 링크 위치·속도 해석 검증.

비교 대상 (모두 프로이덴슈타인 해와 '독립적으로' 구현):
  1) 교과서 값: Norton, Design of Machinery, 예제 4-1 (a=40, b=120, c=80, d=100, θ2=40°)
  2) 반각 치환형 2차 방정식 (A t² + B t + C = 0, t = tan(θ4/2))
  3) 원 교차 (기하): B 는 원(A, b) 와 원(O4, c) 의 교점
  4) 평행사변형: a=c, b=d 이면 open 해에서 θ4 = θ2
  5) 전달각: 코사인 법칙,  속도비: 수치 미분
"""

import numpy as np
import pytest

from fpd.kinematics.fourbar import (
    coupler_angle,
    freudenstein_coefficients,
    grashof,
    solve_output_angle,
    transmission_angle,
    velocity_ratio,
)

DEG = np.pi / 180


def ang_diff(x, y):
    return np.abs((np.asarray(x) - np.asarray(y) + np.pi) % (2 * np.pi) - np.pi)


def halfangle_roots(theta2, a, b, c, d):
    """교과서 반각 치환형 (Norton 식 4.10). 프로이덴슈타인 모듈과 별개로 구현."""
    k1, k2, k3 = d / a, d / c, (a * a - b * b + c * c + d * d) / (2 * a * c)
    A = np.cos(theta2) - k1 - k2 * np.cos(theta2) + k3
    B = -2 * np.sin(theta2)
    C = k1 - (k2 + 1) * np.cos(theta2) + k3
    disc = B * B - 4 * A * C
    if disc < 0:
        return []
    s = np.sqrt(disc)
    return [2 * np.arctan2(-B + s, 2 * A), 2 * np.arctan2(-B - s, 2 * A)]


def circle_roots(theta2, a, b, c, d):
    """원 교차: A 중심 반지름 b, O4 중심 반지름 c 인 두 원의 교점 → θ4."""
    A = np.array([a * np.cos(theta2), a * np.sin(theta2)])
    O4 = np.array([d, 0.0])
    v = O4 - A
    L = np.hypot(*v)
    if L > b + c or L < abs(b - c):
        return []
    x = (b * b - c * c + L * L) / (2 * L)  # A 에서 교점 현의 중점까지
    h = np.sqrt(max(b * b - x * x, 0.0))
    u = v / L
    n = np.array([-u[1], u[0]])
    pts = [A + x * u + h * n, A + x * u - h * n]
    return [np.arctan2(p[1], p[0] - d) for p in pts]


def test_freudenstein_coefficients_hand_calc():
    k1, k2, k3 = freudenstein_coefficients(40, 120, 80, 100)
    assert k1 == pytest.approx(2.5)
    assert k2 == pytest.approx(1.25)
    # K3 = (1600 - 14400 + 6400 + 10000) / (2*40*80) = 3600/6400
    assert k3 == pytest.approx(0.5625)


def test_norton_example_4_1_open():
    a, b, c, d = 40, 120, 80, 100
    th2 = 40 * DEG
    sols = {br: solve_output_angle(th2, a, b, c, d, br).theta4 for br in (1, -1)}
    # open 해: θ4 = 57.325°, θ3 = 20.298°
    th4_open = sols[1]
    assert np.degrees(th4_open) == pytest.approx(57.325, abs=1e-3)
    assert np.degrees(coupler_angle(th2, th4_open, a, c, d)) == pytest.approx(20.298, abs=1e-3)
    # 다른 해(crossed)는 원 교차의 나머지 교점과 같아야 한다
    geo = circle_roots(th2, a, b, c, d)
    assert min(ang_diff(sols[-1], g) for g in geo) < 1e-10


@pytest.mark.parametrize("seed", range(5))
def test_matches_halfangle_and_circle_and_satisfies_equation(seed):
    rng = np.random.default_rng(seed)
    checked = 0
    while checked < 40:
        a, b, c, d = rng.uniform(5, 40, size=4)
        th2 = rng.uniform(-np.pi, np.pi)
        sols = [solve_output_angle(th2, a, b, c, d, br) for br in (1, -1)]
        ok = bool(sols[0].valid)
        geo = circle_roots(th2, a, b, c, d)
        half = halfangle_roots(th2, a, b, c, d)
        assert ok == (len(geo) == 2) == (len(half) == 2)
        if not ok:
            continue
        checked += 1
        k1, k2, k3 = freudenstein_coefficients(a, b, c, d)
        for s in sols:
            th4 = float(s.theta4)
            # 프로이덴슈타인 식 잔차
            assert k1 * np.cos(th4) - k2 * np.cos(th2) + k3 == pytest.approx(np.cos(th2 - th4), abs=1e-9)
            assert min(ang_diff(th4, g) for g in geo) < 1e-8
            assert min(ang_diff(th4, h) for h in half) < 1e-8
            # 커플러 길이가 실제로 b 인지
            A = a * np.array([np.cos(th2), np.sin(th2)])
            B = np.array([d + c * np.cos(th4), c * np.sin(th4)])
            assert np.hypot(*(B - A)) == pytest.approx(b, rel=1e-10)


def test_parallelogram_open_branch_follows_input():
    a, b, c, d = 15.0, 40.0, 15.0, 40.0
    th2 = np.linspace(0.2, 2.8, 30)
    best = None
    for br in (1, -1):
        th4 = solve_output_angle(th2, a, b, c, d, br).theta4
        err = np.max(ang_diff(th4, th2))
        best = err if best is None else min(best, err)
    assert best < 1e-10


def test_assembly_impossible():
    s = solve_output_angle(np.linspace(-np.pi, np.pi, 50), 10, 10, 10, 100, 1)
    assert not np.any(s.valid)
    assert np.all(np.isnan(s.theta4))
    assert np.all(s.assembly_excess > 0)


def test_transmission_angle_law_of_cosines():
    a, b, c, d = 40, 120, 80, 100
    th2 = np.linspace(0, 2 * np.pi, 73)
    s = solve_output_angle(th2, a, b, c, d, 1)
    th3 = coupler_angle(th2, s.theta4, a, c, d)
    mu = transmission_angle(th3, s.theta4)
    # |A - O4|² = b² + c² − 2bc cos μ
    diag2 = (a * np.cos(th2) - d) ** 2 + (a * np.sin(th2)) ** 2
    mu_ref = np.arccos(np.clip((b * b + c * c - diag2) / (2 * b * c), -1, 1))
    mu_ref = np.minimum(mu_ref, np.pi - mu_ref)
    np.testing.assert_allclose(mu, mu_ref, atol=1e-10)


def test_velocity_ratio_matches_finite_difference():
    a, b, c, d = 12.0, 30.0, 20.0, 28.0
    th2 = np.linspace(0.3, 2.0, 20)
    h = 1e-6
    for br in (1, -1):
        s = solve_output_angle(th2, a, b, c, d, br)
        if not np.all(s.valid):
            continue
        th3 = coupler_angle(th2, s.theta4, a, c, d)
        w = velocity_ratio(th2, th3, s.theta4, a, c)
        sp = solve_output_angle(th2 + h, a, b, c, d, br).theta4
        sm = solve_output_angle(th2 - h, a, b, c, d, br).theta4
        fd = ((sp - sm + np.pi) % (2 * np.pi) - np.pi) / (2 * h)
        np.testing.assert_allclose(w, fd, rtol=1e-5, atol=1e-6)


def test_grashof_classification():
    assert grashof(40, 120, 80, 100).is_grashof  # S+L=160 < P+Q=180, 최단=입력 → crank-rocker
    assert "crank-rocker" in grashof(40, 120, 80, 100).kind
    g = grashof(50, 100, 70, 60)  # S+L=150 > P+Q=130
    assert not g.is_grashof and "non-Grashof" in g.kind
    assert "change-point" in grashof(40, 100, 80, 60).kind  # 140 = 140


def test_invalid_inputs():
    with pytest.raises(ValueError):
        freudenstein_coefficients(0, 1, 1, 1)
    with pytest.raises(ValueError):
        solve_output_angle(0.0, 1, 1, 1, 1, 0)
