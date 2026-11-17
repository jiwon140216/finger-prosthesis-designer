"""최적화 결과가 팀 목표(±5°, 전달각 ≥ 40°, 제약 만족, 서로 다른 3안)를 지키는지."""

import dataclasses

import numpy as np
import pytest

from fpd.config import config_from_dict, default_config
from fpd.kinematics.type_a import ATypeDesign, evaluate
from fpd.optimize.type_a import (
    INFEASIBLE_OFFSET,
    cost_from_evaluation,
    family_bounds,
    optimize_a_type,
    tolerance_sensitivity,
)


def quick(cfg):
    return dataclasses.replace(
        cfg, optimizer=dataclasses.replace(cfg.optimizer, maxiter=60, popsize=10, tolerance_samples=40)
    ).validate()


@pytest.fixture(scope="module")
def default_result():
    return optimize_a_type(quick(default_config()))


@pytest.mark.slow
def test_default_finger_meets_team_targets(default_result):
    res = default_result
    assert len(res.candidates) == 3
    for c in res.candidates:
        ev = c.evaluation  # 201점으로 다시 평가한 값
        assert c.feasible, ev.violations
        assert ev.max_abs_error_deg <= 5.0
        assert ev.min_transmission_deg >= 40.0 - 1e-6
        assert np.all(ev.motion.valid)
        assert np.all(ev.motion.dip_rate >= 0)
    # 서로 다른 설계여야 한다
    xs = [c.x for c in res.candidates]
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            assert np.max(np.abs(xs[i] - xs[j])) > res.config.optimizer.dedupe_mm
    # 순위는 목적함수 오름차순
    costs = [c.cost for c in res.candidates]
    assert costs == sorted(costs)


@pytest.mark.slow
def test_bounds_respected(default_result):
    cfg = default_result.config
    for c in default_result.candidates:
        for x, (lo, hi) in zip(c.x, family_bounds(cfg, c.family)):
            assert lo - 1e-9 <= x <= hi + 1e-9


@pytest.mark.slow
def test_measured_contralateral_table():
    # 반대손 측정 예: 초반엔 DIP 가 덜 굽고 후반에 많이 굽는 비선형 곡선
    table = [[0, 0], [20, 6], [40, 18], [60, 34], [80, 50], [90, 58]]
    cfg = quick(config_from_dict({"motion": {"pip_max_deg": 90}, "target": {"mode": "table", "table": table}}))
    res = optimize_a_type(cfg)
    assert res.candidates
    best = res.candidates[0].evaluation
    assert best.max_abs_error_deg <= 5.0


def test_infeasible_design_costs_more_than_offset():
    cfg = default_config()
    bad = ATypeDesign.from_reference_pose((-2.0, -6.5), (-8.0, 20.0), (25.0, 0.0), 0, 0)
    ev = evaluate(bad, cfg)
    assert not ev.feasible
    assert cost_from_evaluation(ev) > INFEASIBLE_OFFSET


def test_tolerance_sensitivity_zero_sigma_equals_nominal():
    cfg = default_config()
    d = ATypeDesign.from_reference_pose((-1.95, -6.43), (-8.92, 3.33), (25.0, 0.0), 0, 0)
    r = tolerance_sensitivity(d, cfg, sigma_mm=0.0, n=5, adjust_range_mm=0.0)
    nominal = evaluate(d, cfg, np.linspace(0, 100, 41)).max_abs_error_deg
    assert r["assembly_rate"] == 1.0
    assert r["max_error_p95_deg"] == pytest.approx(nominal, abs=1e-9)
    assert r["within_tolerance_rate"] == 1.0


def test_coupler_adjustment_never_hurts():
    cfg = default_config()
    d = ATypeDesign.from_reference_pose((-1.95, -6.43), (-8.92, 3.33), (25.0, 0.0), 0, 0)
    r = tolerance_sensitivity(d, cfg, sigma_mm=0.3, n=40, seed=3, adjust_range_mm=1.0)
    assert r["adjusted_within_tolerance_rate"] >= r["within_tolerance_rate"]
    assert r["adjusted_max_error_p95_deg"] <= r["max_error_p95_deg"] + 1e-9


def test_percentile_with_assembly_failures_is_inf_not_nan():
    """리뷰 지적: 조립 실패(inf)가 섞이면 보간 분위수가 nan 이 되던 문제."""
    cfg = default_config()
    # 기준 자세 근처에서 겨우 조립되는 설계 + 큰 공차 → 상당수 조립 실패
    d = ATypeDesign.from_reference_pose((-1.95, -6.43), (-8.92, 3.33), (25.0, 0.0), 0, 0)
    r = tolerance_sensitivity(d, cfg, sigma_mm=3.0, n=60, seed=1, adjust_range_mm=0.0)
    assert r["assembly_rate"] < 0.95
    assert not np.isnan(r["max_error_p95_deg"])
    assert np.isinf(r["max_error_p95_deg"])


@pytest.mark.slow
def test_large_sigma_does_not_mark_feasible_family_as_rejected():
    """리뷰 지적: 강건성 항 때문에 목적함수가 10 을 넘어도 제약을 만족하면 '실현 가능' 이어야 한다."""
    cfg = quick(config_from_dict({"optimizer": {"tolerance_sigma_mm": 0.8}}))
    res = optimize_a_type(cfg)
    assert res.candidates
    assert any(c.cost > INFEASIBLE_OFFSET for c in res.candidates)  # 이번 설정에선 실제로 10 초과
    fams = {c.family for c in res.candidates}
    assert all(res.family_status[f] == "제약 만족" for f in fams)
    assert not ({c.family for c in res.rejected} & fams)
