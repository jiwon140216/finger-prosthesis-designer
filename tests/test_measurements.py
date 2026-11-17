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


def test_checks_skip_defaulted_fields():
    """재지 않은(기본값) 치수와 비교해 '다시 재라' 고 하면 안 된다."""
    f = dataclasses.replace(F, proximal_length=36.0)  # 반대쪽 D16 은 기본값 42
    assert any("양손" in m for m in check_measurements(f))
    assert not any("양손" in m for m in check_measurements(f, ("contra_proximal_length",)))
    f = dataclasses.replace(F, proximal_width=24.0, proximal_height=21.0)  # 둘레 D04 는 기본값 57
    assert any("D04" in m for m in check_measurements(f))
    assert not any("D04" in m for m in check_measurements(f, ("proximal_circumference",)))


def test_ring_zone_clamp_only_when_measured():
    # D05 를 안 쟀으면 기본값 22 로 탐색 범위를 자르지 않는다 (D01 비율만)
    cfg = config_from_dict({"finger": {"proximal_length": 60.0}})
    assert family_bounds(cfg, "Ap-Bd")[0][0] == pytest.approx(-0.5 * 60.0)
    cfg = config_from_dict({"finger": {"proximal_length": 60.0, "ring_zone_length": 22.0}})
    assert family_bounds(cfg, "Ap-Bd")[0][0] == pytest.approx(-22.0)


def test_empty_crank_range_is_config_error():
    from fpd.config import ConfigError

    with pytest.raises(ConfigError, match="크랭크 핀 x 범위"):
        config_from_dict({"finger": {"ring_zone_length": 14.0}, "design": {"crank_x_range_frac": [-0.5, -0.4]}})


def test_default_config_marks_everything_defaulted():
    from fpd.config import default_config

    cfg = default_config()
    assert set(cfg.defaulted_finger_fields) == {f.name for f in dataclasses.fields(FingerDimensions)}
    assert cfg.ring_zone_measured is False


def test_defaulted_fields_survive_round_trip():
    cfg = config_from_dict({"finger": {"proximal_length": 40, "middle_length": 24}})
    d = cfg.to_dict()
    assert "distal_length" in d["defaulted_finger_fields"]
    again = config_from_dict(d)  # result.json 의 config 를 다시 넣어도 '기본값' 표시 유지
    assert set(again.defaulted_finger_fields) == set(cfg.defaulted_finger_fields)
    assert again == cfg
    from fpd.config import ConfigError

    with pytest.raises(ConfigError):
        config_from_dict({**d, "defaulted_finger_fields": ["no_such_field"]})
    with pytest.raises(ConfigError):
        config_from_dict({**d, "defaulted_finger_fields": "distal_length"})


def test_input_warnings_combines_both():
    from fpd.measurements import input_warnings

    cfg = config_from_dict({"finger": {"proximal_length": 36.0}})
    msgs = input_warnings(cfg)
    assert any("기본값" in m for m in msgs)
    assert not any("양손" in m for m in msgs)  # D16 이 기본값이므로 대칭 점검은 건너뜀
    assert input_warnings(load_config(ROOT / "configs" / "example_a_type.yaml")) == []


@pytest.mark.parametrize(
    "change,defaulted,keyword",
    [
        # 폭은 둘 다 실측인데 높이 한쪽이 기본값이어도 폭 비교는 해야 한다 (Codex 리뷰 지적)
        ({"stump_tip_width": 20.0}, ("stump_tip_height",), "분할형"),
        ({"stump_tip_height": 18.0}, ("stump_tip_width",), "분할형"),
        ({"pip_width": 16.0}, ("pip_height",), "PIP 관절"),
        ({"dip_height": 21.0}, ("dip_width",), "DIP"),
    ],
)
def test_width_and_height_checks_are_gated_independently(change, defaulted, keyword):
    msgs = check_measurements(dataclasses.replace(F, **change), defaulted)
    assert any(keyword in m for m in msgs), msgs
    # 비교 대상 자체가 기본값이면 건너뛴다
    field = next(iter(change))
    assert not any(keyword in m for m in check_measurements(dataclasses.replace(F, **change), (field,)))
