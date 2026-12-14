"""명령줄 실행 → 결과 파일이 만들어지는지 (빠른 설정)."""

import json

import pytest

from fpd.cli import main


def test_init_config(tmp_path):
    p = tmp_path / "sub" / "a.yaml"
    assert main(["init-config", str(p)]) == 0
    assert p.exists()
    assert main(["init-config", str(p)]) == 1  # 덮어쓰기 방지
    assert main(["init-config", str(p), "--force"]) == 0


def test_bad_config_returns_error(tmp_path, capsys):
    p = tmp_path / "bad.yaml"
    p.write_text("finger:\n  proximal_length: -3\n", encoding="utf-8")
    assert main(["a-type", str(p), "--out", str(tmp_path / "o")]) == 1
    assert "입력 오류" in capsys.readouterr().err


def test_malformed_yaml_returns_error(tmp_path, capsys):
    p = tmp_path / "bad.yaml"
    p.write_text("motion:\n  pip_min_deg: '0'\n", encoding="utf-8")
    assert main(["a-type", str(p), "--out", str(tmp_path / "o")]) == 1
    assert "입력 오류" in capsys.readouterr().err
    p.write_text("finger: [1, 2\n", encoding="utf-8")
    assert main(["a-type", str(p), "--out", str(tmp_path / "o")]) == 1


def test_missing_config_file(tmp_path, capsys):
    assert main(["a-type", str(tmp_path / "없음.yaml"), "--out", str(tmp_path / "o")]) == 1
    assert "찾을 수 없습니다" in capsys.readouterr().err


@pytest.mark.slow
def test_a_type_quick_run_writes_outputs(tmp_path):
    cfg = tmp_path / "a.yaml"
    assert main(["init-config", str(cfg)]) == 0
    out = tmp_path / "결과 폴더"  # 한글·공백 경로 (Windows 사용자 폴더 대비)
    assert main(["a-type", str(cfg), "--out", str(out), "--quick", "--no-anim"]) == 0
    for name in ("report.md", "result.json", "summary.png", "linkage_design1.png", "curves_design1.csv"):
        assert (out / name).exists(), name
    data = json.loads((out / "result.json").read_text(encoding="utf-8"))  # NaN 없이 표준 JSON
    assert data["units"] == {"length": "mm", "angle": "deg"}
    assert len(data["candidates"]) >= 1
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "추천 설계안" in report
    assert "| D22 |" in report  # 입력 치수 22곳 모두 표에
