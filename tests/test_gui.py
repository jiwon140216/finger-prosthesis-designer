"""창 프로그램 시험 (화면 없이 offscreen 으로).

3D 가속(OpenGL) 없이 도는 정지 그림 모드로 설계 → 3D 모델 흐름을 실제로 눌러 본다.
"""

import dataclasses
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
pytest.importorskip("cadquery")

from fpd.config import default_config  # noqa: E402
from fpd.gui import app as G  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _small(cfg):
    return dataclasses.replace(
        cfg, optimizer=dataclasses.replace(cfg.optimizer, maxiter=20, popsize=6, tolerance_samples=20, alt_robustness_weights=())
    ).validate()


def _wait(app, w, limit=300):
    t0 = time.time()
    while w.is_busy():
        app.processEvents()
        time.sleep(0.02)
        assert time.time() - t0 < limit, "작업이 끝나지 않음"
    app.processEvents()


def test_input_panel_round_trip(qapp):
    cfg = default_config()
    w = G.MainWindow(cfg, enable_3d=False)
    w.panel.speed.setCurrentIndex(1)  # 보통 = 최적화 설정 그대로
    out = w.panel.config()
    assert out.finger == cfg.finger
    assert out.parts == cfg.parts
    assert out.motion == cfg.motion
    assert out.optimizer == cfg.optimizer
    assert set(out.defaulted_finger_fields) == set(cfg.defaulted_finger_fields)
    # 실측 체크 → 기본값 목록에서 빠짐
    w.panel.checks["middle_length"].setChecked(True)
    assert "middle_length" not in w.panel.config().defaulted_finger_fields
    w.close()


def test_part_presets(qapp):
    w = G.MainWindow(default_config(), enable_3d=False)
    assert w.panel.preset.currentIndex() == 0  # 기본값 = 기능형 표준
    w.panel.preset.setCurrentIndex(1)
    w.panel._apply_preset(1)
    parts = w.panel.config().parts
    for k, v in G.PART_PRESETS[1][1].items():
        assert getattr(parts, k) == pytest.approx(v)
    w.panel.link_t.setValue(2.5)  # 손으로 바꾸면 '직접 입력'
    assert w.panel.preset.currentIndex() == len(G.PART_PRESETS)
    w.close()


def test_boundary_faces_of_single_tet():
    import numpy as np

    f = G._boundary_faces(np.array([[0, 1, 2, 3], [1, 2, 3, 4]]))
    assert len(f) == 6  # 공유면 (1,2,3) 은 빠짐


def test_design_then_cad_flow(qapp, tmp_path):
    w = G.MainWindow(_small(default_config()), enable_3d=False)
    w.panel.speed.setCurrentIndex(1)
    w.panel.load(_small(default_config()))
    w.show()
    w.on_design()
    _wait(qapp, w)
    assert w.cand_box.count() >= 1
    assert w.bundle is not None and w.st_table.rowCount() > 5
    assert w.b_cad.isEnabled()
    w.on_cad()
    _wait(qapp, w)
    assert w.cad_meshes and w.bundle.cad is not None
    assert "겹침" in w.cad_info.text()
    w.on_pose(60)  # 정지 그림 모드 그리기
    assert (w._tmp / "pose.png").exists()
    out = w.save_results(tmp_path / "out", block=True)
    names = {p.name for p in out.rglob("*") if p.is_file()}
    assert {"report.md", "strength.json", "coupler.stl", "assembly.step", "input.yaml"} <= names
    from fpd.config import load_config

    again = load_config(out / "input.yaml")  # 저장한 입력을 다시 열 수 있어야 함
    assert again.finger == w.cfg.finger and again.parts == w.cfg.parts and again.optimizer == w.cfg.optimizer
    # Codex 리뷰: 실측하지 않은(기본값) 치수 표시도 저장·재로딩 후 그대로
    assert set(again.defaulted_finger_fields) == set(w.cfg.defaulted_finger_fields) and again.defaulted_finger_fields
    w.close()
