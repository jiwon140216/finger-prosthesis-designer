"""치수 목록(D01~D22)과 측정값 자동 점검."""

import dataclasses
import math
from pathlib import Path

import pytest

from fpd.config import FingerDimensions, config_from_dict, load_config
from fpd.measurements import DIMENSIONS, check_measurements, defaulted_warning, ellipse_perimeter
from fpd.optimize.type_a import family_bounds

ROOT = Path(__file__).resolve().parents[1]
F = FingerDimensions()


def test_catalog_matches_dataclass_and_docs():
    assert [d.field for d in DIMENSIONS] == [f.name for f in dataclasses.fields(FingerDimensions)]
    assert [d.code for d in DIMENSIONS] == [f"D{i:02d}" for i in range(1, 23)]
    doc = (ROOT / "docs" / "dimensions.md").read_text(encoding="utf-8")
    yaml_text = (ROOT / "configs" / "example_a_type.yaml").read_text(encoding="utf-8")
    for d in DIMENSIONS:
        assert d.code in doc, d.code
        assert f"`{d.field}`" in doc, d.field  # 기록지 → YAML 이름
        assert f"{d.field}:" in yaml_text and d.code in yaml_text, d.field


def test_ellipse_perimeter():
    assert ellipse_perimeter(10, 10) == pytest.approx(10 * math.pi)
    # 라마누잔 근사: 장축 20, 단축 10 → 48.4422
    assert ellipse_perimeter(20, 10) == pytest.approx(48.4422, abs=1e-3)


def test_defaults_raise_no_warnings():
    assert check_measurements(F) == []


@pytest.mark.parametrize(
    "change,keyword",
    [
        ({"proximal_circumference": 70.0}, "D04"),
        ({"stump_circumference": 40.0}, "D11"),
        ({"contra_proximal_length": 36.0}, "양손"),
        ({"stump_tip_width": 18.5}, "분할형"),
        ({"ring_zone_length": 9.0}, "흔들릴"),
        ({"ring_zone_length": 45.0}, "D05"),
        ({"mcp_width": 17.0}, "MCP"),
        ({"pip_width": 16.0}, "PIP 관절"),
        ({"dip_height": 21.0}, "DIP"),
        ({"middle_length": 36.0, "stump_length": 12.0}, "D17/D16"),
        ({"distal_length": 30.0}, "D18/D17"),
    ],
)
def test_each_check_fires(change, keyword):
    msgs = check_measurements(dataclasses.replace(F, **change))
    assert any(keyword in m for m in msgs), msgs


def test_defaulted_fields_are_tracked():
    cfg = load_config(ROOT / "configs" / "example_a_type.yaml")
    assert cfg.defaulted_finger_fields == ()
    cfg = config_from_dict({"finger": {"proximal_length": 40, "middle_length": 24}})
    assert "proximal_length" not in cfg.defaulted_finger_fields
    assert "distal_length" in cfg.defaulted_finger_fields
    msg = defaulted_warning(cfg.defaulted_finger_fields)
    assert "D18" in msg and "기본값" in msg
    assert defaulted_warning(()) is None


def test_ring_zone_limits_crank_pin_range():
    cfg = config_from_dict({"finger": {"ring_zone_length": 14.0}})
    lo, hi = family_bounds(cfg, "Ap-Bd")[0]
    assert lo == pytest.approx(-14.0) and hi == pytest.approx(0.0)
    cfg = config_from_dict({"finger": {"ring_zone_length": 30.0}})
    assert family_bounds(cfg, "Ap-Bd")[0][0] == pytest.approx(-0.5 * 42.0)  # D01 비율 쪽이 더 좁음
