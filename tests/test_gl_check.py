"""3D 화면 사전 시험(자식 프로세스) 시험.

자식이 죽거나 멈추거나 OpenGL 이 낮아도 본 창은 죽지 않고 정지 그림으로 넘어가야 한다.
실제 그래픽 드라이버 문제는 여기서 만들 수 없으므로 FPD_GL_PROBE_TEST 로 자식의 결과를 흉내 낸다.
"""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from fpd.gui import gl_check as GC  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _probe(monkeypatch, test: str, modes=("auto", "desktop"), timeout="5"):
    monkeypatch.setenv("FPD_GL_PROBE_TEST", test)
    monkeypatch.setattr(GC, "PROBE_TIMEOUT_S", float(timeout))
    return GC.GlProbe(modes=modes)


def test_probe_success(qapp, monkeypatch):
    r = _probe(monkeypatch, "ok").wait()
    assert r.ok and r.mode == "auto" and len(r.attempts) == 1
    assert "3D 화면 사용" in r.summary()


def test_probe_crash_falls_back_after_both_modes(qapp, monkeypatch):
    p = _probe(monkeypatch, "crash")
    got = []
    p.finished.connect(got.append)
    r = p.wait()
    assert not r.ok
    assert [a["mode"] for a in r.attempts] == ["auto", "desktop"]  # 그래픽 카드 OpenGL 강제로 한 번 더 시도
    assert all(a["code"] == 7 for a in r.attempts)
    assert "비정상 종료" in r.reason and "정지 그림" in r.summary()
    assert got and got[0] is r  # 끝났다는 신호가 한 번 나감


def test_probe_hang_is_killed(qapp, monkeypatch):
    r = _probe(monkeypatch, "hang", modes=("auto",), timeout="3").wait()
    assert not r.ok and "끝나지 않음" in r.reason
    assert r.seconds < 30


def test_probe_missing_program(qapp, monkeypatch):
    monkeypatch.setattr(GC, "probe_command", lambda out: ("/nonexistent/fpd_probe_exe", []))
    r = GC.GlProbe(modes=("auto",)).wait()
    assert not r.ok and "시작하지 못함" in r.reason


def test_ensure_ready_uses_probe_result(qapp, monkeypatch):
    GC._reset_for_tests()
    try:
        monkeypatch.setenv("FPD_GL_PROBE_TEST", "crash")
        monkeypatch.setattr(GC, "PROBE_TIMEOUT_S", 5.0)
        ok, why = GC.ensure_ready()
        assert not ok and "비정상 종료" in why
        assert GC.ensure_ready() == (ok, why)  # 결과를 기억 (두 번째 3D 화면이 다시 시험하지 않음)
    finally:
        GC._reset_for_tests()


def test_gl_too_old():
    assert GC.gl_too_old({"version": [4, 5]}) == ""
    assert "3.2" in GC.gl_too_old({"version": [3, 1], "renderer": "x"})
    assert "ES" in GC.gl_too_old({"version": [3, 2], "gles": True})
    assert GC.gl_too_old({"error": "없음"}) == "없음"


def test_surface_format_matches_pyvistaqt(qapp):
    rwi = pytest.importorskip("pyvistaqt.rwi")
    a, b = GC.surface_format(), rwi._default_format()
    assert (a.majorVersion(), a.minorVersion()) == (b.majorVersion(), b.minorVersion())
    assert a.profile() == b.profile() and a.renderableType() == b.renderableType()
    assert a.swapBehavior() == b.swapBehavior() and a.depthBufferSize() == b.depthBufferSize()
    # pyvistaqt 가 고치는 함수(Windows OpenGL DLL 연결)가 아직 있는지 — 이름이 바뀌면 고침이 조용히 사라진다
    assert hasattr(rwi.QVTKRenderWindowInteractor, "_set_symbol_loader")


def test_is_red():
    assert GC.is_red((171, 20, 19)) and not GC.is_red((255, 255, 255)) and not GC.is_red((0, 0, 0))
