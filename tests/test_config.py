"""입력(YAML/dataclass) 검증."""

from pathlib import Path

import pytest

from fpd.config import ConfigError, config_from_dict, default_config, load_config
from fpd.targets import target_dip_deg
from fpd.templates import EXAMPLE_A_TYPE_YAML

ROOT = Path(__file__).resolve().parents[1]


def test_template_matches_example_file():
    assert (ROOT / "configs" / "example_a_type.yaml").read_text(encoding="utf-8") == EXAMPLE_A_TYPE_YAML


def test_example_loads_and_matches_defaults():
    cfg = load_config(ROOT / "configs" / "example_a_type.yaml")
    d = default_config()
    assert cfg.finger == d.finger
    assert cfg.motion == d.motion
    assert cfg.design == d.design
    assert cfg.optimizer == d.optimizer
    assert cfg.target.ratio == pytest.approx(d.target.ratio, abs=1e-4)


@pytest.mark.parametrize(
    "raw,msg",
    [
        ({"finger": {"proximal_length": -1}}, "양수"),
        ({"finger": {"stump_length": 30, "middle_length": 25}}, "A형"),
        ({"finger": {"nail": 3}}, "알 수 없는 항목"),
        ({"motion": {"pip_min_deg": 50, "pip_max_deg": 40}}, "PIP 범위"),
        ({"target": {"mode": "table", "table": [[0, 0], [50, 30]]}}, "덮지 못합니다"),
        ({"target": {"mode": "table", "table": [[0, 0], [60, 30], [50, 40], [100, 60]]}}, "오름차순"),
        ({"target": {"mode": "spline"}}, "mode"),
        ({"design": {"min_transmission_deg": 95}}, "0~90"),
        ({"bogus": {}}, "최상위"),
        # 리뷰 지적: 형식이 틀린 값은 traceback 이 아니라 입력 오류로
        ({"motion": {"pip_min_deg": "0"}}, "숫자"),
        ({"finger": 5}, "형태"),
        ({"design": {"crank_x_range_frac": [1]}}, "두 값"),
        ({"target": {"mode": "table", "table": [[0, 0, 1], [100, 60]]}}, "두 값"),
        ({"optimizer": {"seed": -1}}, "seed"),
        ({"optimizer": {"top_k": 2.5}}, "정수"),
        (["finger"], "최상위"),
        ({"parts": {"pin_press_interference_mm": 0.5}}, "pin_press_interference_mm"),
        ({"parts": {"pin_running_clearance_mm": 0.1, "pin_press_interference_mm": -0.2}}, "압입 구멍"),
        ({"parts": {"plate_thickness_mm": 1.2}}, "박히는 깊이"),
    ],
)
def test_invalid_inputs_are_rejected(raw, msg):
    with pytest.raises(ConfigError, match=msg):
        config_from_dict(raw)


def test_target_ratio_and_table():
    cfg = default_config()
    assert target_dip_deg(cfg.target, 90.0) == pytest.approx(60.0)
    cfg = config_from_dict({"target": {"mode": "table", "table": [[0, 0], [50, 20], [100, 70]]}})
    assert target_dip_deg(cfg.target, 25.0) == pytest.approx(10.0)
    assert target_dip_deg(cfg.target, 75.0) == pytest.approx(45.0)


def test_bad_yaml_syntax_is_config_error(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("finger: [1, 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML"):
        load_config(p)


def test_integer_values_accepted_for_float_fields():
    cfg = config_from_dict({"finger": {"proximal_length": 40}, "motion": {"pip_max_deg": 90}})
    assert cfg.finger.proximal_length == 40.0 and isinstance(cfg.finger.proximal_length, float)
