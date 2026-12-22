"""기준값(골든) 시험: 저장해 둔 설계안 하나를 같은 치수·하중으로 다시 계산해 숫자가 그대로인지 본다.

계산 코드를 일부러 바꿔서 숫자가 바뀌는 게 맞다면 기준 파일을 새로 만든다 (설계안은 그대로 두고 값만 갱신):

    fpd baseline --ref tests/golden/example_a_type.json --save tests/golden/example_a_type.json

그러면 PR 의 JSON 변경분에 '어떤 숫자가 얼마나 바뀌었는지' 가 그대로 남는다.
"""

from pathlib import Path

import pytest

from fpd import baseline as B

REF = Path(__file__).parent / "golden" / "example_a_type.json"
UPDATE = f"의도한 변경이면 기준 갱신: fpd baseline --ref {REF.as_posix()} --save {REF.as_posix()}"


@pytest.fixture(scope="module")
def ref():
    return B.load_baseline(REF)


def _check(ref, values, keys):
    rows = [r for r in B.compare({k: ref["values"][k] for k in keys}, values) if r.key in keys]
    bad = [r for r in rows if r.status != "같음"]
    assert not bad, "\n".join(["기준값과 다름:"] + B.format_rows(bad) + [UPDATE])


def test_golden_inputs_unchanged(ref):
    """기준 파일의 입력(치수 YAML + 코드 안 하중·재료)과 지금 코드의 하중·재료가 같은지."""
    cfg = B.baseline_config(ref)
    diffs = B.input_differences(ref, cfg, include_optimizer=True)
    assert not diffs, "\n".join(["입력이 기준과 다름:"] + diffs + [UPDATE])


def test_golden_kinematics_statics_strength(ref):
    cfg, design = B.baseline_config(ref), B.design_from_dict(ref["design"])
    values = B.measure(cfg, design, fem=False)
    keys = [k for k in ref["values"] if not k.startswith(B.FEM_PREFIX)]
    assert len(keys) > 50
    _check(ref, values, keys)
    assert set(values) == set(keys), "항목 이름이 바뀌었거나 새 항목이 생김. " + UPDATE


@pytest.mark.slow
def test_golden_fem(ref):
    pytest.importorskip("gmsh")
    pytest.importorskip("skfem")
    cfg, design = B.baseline_config(ref), B.design_from_dict(ref["design"])
    values = B.measure(cfg, design, fem=True, fem_mesh=tuple(ref["settings"]["fem_mesh_mm"]))
    keys = [k for k in ref["values"] if k.startswith(B.FEM_PREFIX)]
    assert len(keys) == 40
    _check(ref, values, keys)


def test_compare_flags_changes():
    old = {"a": 1.0, "b": 2.0, "FEM x": 10.0, "c": "inf", "gone": 1.0}
    new = {"a": 1.0 + 5e-5, "b": 2.1, "FEM x": 10.15, "c": "inf", "added": 3.0}
    st = {r.key: r.status for r in B.compare(old, new)}
    assert st == {"a": "같음", "b": "변화", "FEM x": "같음", "c": "같음", "gone": "없어짐", "added": "새 항목"}
    assert {r.key: r.status for r in B.compare({"FEM x": 10.0}, {"FEM x": 10.3})} == {"FEM x": "변화"}


def test_cli_baseline_roundtrip(tmp_path, ref):
    """--ref 로 비교하면 0, 기준 값을 하나 바꿔 두면 1 과 비교표가 나온다."""
    import json

    from fpd.cli import main

    data = dict(ref)
    data["settings"] = dict(ref["settings"], fem=False)
    data["values"] = {k: v for k, v in ref["values"].items() if not k.startswith(B.FEM_PREFIX)}
    p = tmp_path / "기준 값.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert main(["baseline", "--ref", str(p)]) == 0

    key = "기능형 20N/커플러 최대 힘 [N]"
    data["values"][key] = data["values"][key] * 1.1
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    md = tmp_path / "비교.md"
    assert main(["baseline", "--ref", str(p), "--report", str(md)]) == 1
    text = md.read_text(encoding="utf-8")
    assert "**1개 바뀜**" in text and key in text

    # --ref 와 --save 를 같이 주면 설계안은 그대로 두고 값만 갱신
    out = tmp_path / "새 기준.json"
    assert main(["baseline", "--ref", str(p), "--save", str(out)]) == 0
    new = B.load_baseline(out)
    assert new["design"] == ref["design"]
    assert new["values"][key] == pytest.approx(ref["values"][key], rel=1e-9)
