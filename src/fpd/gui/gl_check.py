"""3D 화면(VTK + OpenGL)을 이 PC 에서 쓸 수 있는지 별도 프로세스에서 먼저 시험한다.

왜 따로 시험하나:
  OpenGL 3.2 를 제대로 주지 못하는 PC(가상 머신, 원격 데스크톱, 오래된 내장 그래픽, GitHub 빌드 서버 등)에서는
  VTK 가 OpenGL 을 초기화하는 순간(QOpenGLWidget.initializeGL → vtkOpenGLRenderWindow.OpenGLInit)
  접근 위반으로 프로세스가 통째로 죽는다. 파이썬 예외가 아니라서 try/except 로 막을 수 없다.
  그래서 본 창과 같은 순서(창 표시 → QtInteractor → 구 하나 그리기 → 화면 읽기)를 자식 프로세스에서 먼저 해 보고,
  성공했을 때만 본 창에서 3D 를 켠다.

시험 순서 (Windows): (1) Qt 가 고른 OpenGL 그대로 → 실패하면 (2) 그래픽 카드 OpenGL 강제(QT_OPENGL=desktop.
Qt 의 그래픽 카드 차단 목록에 걸렸지만 실제로는 OpenGL 3.2 이상인 PC 대비) → 둘 다 실패하면 matplotlib 정지 그림.

Qt 는 그래픽 카드 OpenGL 을 못 쓰는 PC 에서 소프트웨어 OpenGL(opengl32sw.dll)로 넘어간다. PySide6 에 들어 있는 것은
Mesa 11.2 (OpenGL 3.0) 라 VTK 가 못 쓰므로, 실행파일 빌드 때 최신 Mesa llvmpipe(OpenGL 4.5)로 바꿔 넣는다
(build-windows.yml). 이때 VTK 도 Qt 와 같은 DLL 에서 OpenGL 함수를 가져와야 하는데, pyvistaqt 0.13 은 Windows 에서
이 연결을 하지 않아(리눅스용 libGL.so.1 만 시도) VTK 가 시스템 opengl32.dll 을 쓰게 된다 → 서로 다른 OpenGL 이
섞여 죽는다. install_symbol_loader_fix() 가 Qt 가 실제로 쓰는 DLL 의 wglGetProcAddress 를 VTK 에 넘겨 준다.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QObject, QProcess, QProcessEnvironment, QTimer, Signal

MIN_GL = (3, 2)
MODE_NAMES = {"auto": "기본 OpenGL", "desktop": "그래픽 카드 OpenGL 강제"}
PROBE_TIMEOUT_S = float(os.environ.get("FPD_GL_PROBE_TIMEOUT", "90"))  # 시험용으로 줄일 수 있게
_ACCESS_VIOLATION = 0xC0000005


# ---------------------------------------------------------------------------
# 공통: OpenGL 형식, Qt 컨텍스트 정보, Windows DLL 연결
# ---------------------------------------------------------------------------
def surface_format():
    """pyvistaqt 0.13 의 _default_format 과 같은 형식 (데스크톱 OpenGL 3.2 core).
    pyvistaqt 를 import 하면 pyvista·VTK 까지 읽어 시작이 느려지므로 여기서 같은 값을 만든다 (시험으로 같은지 확인)."""
    from PySide6.QtGui import QSurfaceFormat

    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setVersion(*MIN_GL)
    fmt.setSwapBehavior(QSurfaceFormat.SwapBehavior.DoubleBuffer)
    for setter in ("setRedBufferSize", "setGreenBufferSize", "setBlueBufferSize", "setDepthBufferSize", "setAlphaBufferSize"):
        getattr(fmt, setter)(8)
    fmt.setStencilBufferSize(0)
    fmt.setSamples(0)
    return fmt


def prepare_process(mode: str = "auto") -> None:
    """QApplication 을 만들기 전에 부른다. GL 형식은 최상위 창을 만들기 전에 정해야 한다 (pyvistaqt 주의사항 2).
    mode: "auto" (Qt 가 고름) 또는 "desktop" (그래픽 카드 OpenGL 강제)."""
    from PySide6.QtGui import QSurfaceFormat

    os.environ.setdefault("QT_API", "pyside6")
    # 소프트웨어 OpenGL(Mesa)을 쓰게 될 때 llvmpipe 로 고정 (d3d12 경유는 dxil.dll 등이 더 필요하고 PC 마다 다름)
    os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")
    if mode != "auto":
        os.environ["QT_OPENGL"] = mode
    QSurfaceFormat.setDefaultFormat(surface_format())


def qt_gl_module() -> tuple[int, str]:
    """Windows: Qt 가 쓰는 OpenGL DLL (핸들, 경로). Qt 는 소프트웨어 OpenGL 을 고를 때만 opengl32sw.dll 을 읽으므로
    그것이 있으면 그것, 없으면 opengl32.dll."""
    if sys.platform != "win32":
        return 0, ""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    k32.GetModuleHandleW.restype = wintypes.HMODULE
    k32.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    k32.GetModuleFileNameW.restype = wintypes.DWORD
    for name in ("opengl32sw.dll", "opengl32.dll"):
        h = k32.GetModuleHandleW(name)
        if h:
            buf = ctypes.create_unicode_buffer(1024)
            k32.GetModuleFileNameW(h, buf, 1024)
            return int(h), buf.value
    return 0, ""


def _proc_address(module: int, name: bytes) -> int:
    import ctypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetProcAddress.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    k32.GetProcAddress.restype = ctypes.c_void_p
    return int(k32.GetProcAddress(ctypes.c_void_p(module), name) or 0)


def qt_gl_info() -> dict:
    """Qt 가 이 프로세스에서 만드는 OpenGL 컨텍스트 정보 (QGuiApplication 이 있어야 함).
    VTK 를 건드리지 않으므로 드라이버가 나빠도 죽지 않는다 (Qt 는 실패를 False 로 돌려줌)."""
    from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat

    ctx = QOpenGLContext()
    ctx.setFormat(QSurfaceFormat.defaultFormat())
    if not ctx.create():
        return {"error": "OpenGL 컨텍스트를 만들 수 없음"}
    surf = QOffscreenSurface()
    surf.setFormat(ctx.format())
    surf.create()
    try:
        if not ctx.makeCurrent(surf):
            return {"error": "OpenGL 컨텍스트를 쓸 수 없음 (makeCurrent 실패)"}
        fmt = ctx.format()
        info = {
            "version": [fmt.majorVersion(), fmt.minorVersion()],
            "gles": bool(ctx.isOpenGLES()),
            "core": fmt.profile() == QSurfaceFormat.OpenGLContextProfile.CoreProfile,
        }
        try:
            f = ctx.functions()
            info["vendor"] = f.glGetString(0x1F00)
            info["renderer"] = f.glGetString(0x1F01)
            info["gl_version"] = f.glGetString(0x1F02)
        except Exception as e:  # noqa: BLE001
            info["strings_error"] = f"{e.__class__.__name__}: {e}"
        info["module"] = qt_gl_module()[1]
        ctx.doneCurrent()
        return info
    finally:
        surf.destroy()


def gl_too_old(info: dict) -> str:
    """VTK 가 쓸 수 없는 컨텍스트면 이유, 쓸 수 있으면 ''."""
    if "error" in info:
        return info["error"]
    if info.get("gles"):
        return "OpenGL ES 컨텍스트 (데스크톱 OpenGL 필요)"
    v = tuple(info.get("version") or (0, 0))
    if v < MIN_GL:
        return f"OpenGL {v[0]}.{v[1]} ({info.get('renderer', '?')}) — 3.2 이상 필요"
    return ""


def install_symbol_loader_fix() -> None:
    """Windows: VTK 가 Qt 와 같은 OpenGL DLL 에서 함수를 가져오게 한다 (위 설명 참고).
    Qt 가 시스템 opengl32.dll 을 쓰면 VTK 기본 동작과 같으므로 손대지 않는다."""
    if sys.platform != "win32":
        return
    import pyvistaqt.rwi as rwi

    cls = rwi.QVTKRenderWindowInteractor
    if getattr(cls, "_fpd_loader_fix", False):
        return
    orig = getattr(cls, "_set_symbol_loader", None)
    if orig is None:  # pyvistaqt 0.13 의 QOpenGLWidget 판이 아님 (pyproject 에서 0.13 이상을 요구)
        print("[3D] pyvistaqt 에 _set_symbol_loader 가 없어 OpenGL 함수 연결 보정을 건너뜀", file=sys.stderr, flush=True)
        return

    def _set_symbol_loader(self, rw):
        orig(self, rw)
        try:
            h, path = qt_gl_module()
            if h and Path(path).name.lower() != "opengl32.dll":
                gpa = _proc_address(h, b"wglGetProcAddress")
                if gpa:
                    rw.SetOpenGLSymbolLoader2(gpa, h)
                    print(f"[3D] VTK OpenGL 함수: {path}", file=sys.stderr, flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[3D] OpenGL 함수 연결 실패: {e}", file=sys.stderr, flush=True)

    cls._set_symbol_loader = _set_symbol_loader
    cls._fpd_loader_fix = True


def is_red(rgb) -> bool:
    r, g, b = rgb[:3]
    return r > g + 60 and r > b + 60


# ---------------------------------------------------------------------------
# 자식 프로세스: 실제로 3D 창을 만들어 그려 본다
# ---------------------------------------------------------------------------
def _no_crash_dialog() -> None:
    """Windows: 자식이 죽어도 '응답 없음/작동 중지' 대화상자를 띄우지 않게."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
        except Exception:  # noqa: BLE001
            pass


def child_main(argv: list[str]) -> int:
    """자식 프로세스 진입점. 결과는 argv[0] (JSON) 에, 진행 기록·충돌 위치는 같은 이름의 .log 에 남긴다.
    종료 코드: 0 성공, 2 OpenGL 부족, 3 그림이 안 그려짐, 4 파이썬 오류, 5 pyvistaqt 가 낡음, 그 밖 = 충돌. 정리 단계의 충돌을 피하려고 os._exit 로 끝낸다."""
    import faulthandler
    import traceback

    out = Path(argv[0])
    log = open(out.with_suffix(".log"), "w", encoding="utf-8", errors="replace", buffering=1)
    sys.stdout = log
    sys.stderr = log
    faulthandler.enable(file=log)
    _no_crash_dialog()
    res: dict = {"ok": False, "mode": os.environ.get("FPD_GL_MODE", "auto"), "stage": "start"}

    def save(**kw):
        res.update(kw)
        out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        print("stage:", res["stage"], flush=True)

    try:
        code = _child(save, res)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        save(ok=False, reason=f"{e.__class__.__name__}: {e} (단계 {res['stage']})")
        code = 4
    log.flush()
    os._exit(code)


def _child(save, res) -> int:
    save()
    test = os.environ.get("FPD_GL_PROBE_TEST", "")  # 시험용: 죽음·멈춤·성공 흉내
    if test == "crash":
        os._exit(7)
    if test == "hang":
        time.sleep(3600)
    if test == "ok":
        save(ok=True, stage="done", info={"version": [4, 5], "renderer": "test"}, pixel=[200, 30, 30])
        return 0

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QVBoxLayout, QWidget

    prepare_process(res["mode"])
    app = QApplication([sys.argv[0]])
    save(stage="qt_context")
    info = qt_gl_info()
    save(info=info)
    why = gl_too_old(info)
    if why:
        save(reason=why, stage="qt_context_rejected")
        return 2

    # 본 창과 같은 순서: 보이는 창을 먼저 띄우고 그 안에 VTK 창을 나중에 넣는다. 화면 밖에 둬서 사용자에게는 안 보이게.
    save(stage="window")
    w = QMainWindow()
    w.setWindowFlags(Qt.Tool | Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus | Qt.WindowTransparentForInput)
    w.setAttribute(Qt.WA_ShowWithoutActivating)
    central = QWidget()
    lay = QVBoxLayout(central)
    lay.addWidget(QLabel("3D test"))
    w.setCentralWidget(central)
    w.setGeometry(-4000, -4000, 360, 300)
    w.show()
    app.processEvents()

    save(stage="vtk_widget")
    install_symbol_loader_fix()
    import pyvista as pv
    from pyvistaqt import QtInteractor

    p = QtInteractor(central)
    lay.addWidget(p.interactor, 1)
    p.set_background("white")
    p.add_mesh(pv.Sphere(radius=1.0), color=(0.85, 0.1, 0.1))
    p.reset_camera()
    app.processEvents()
    save(stage="vtk_init")  # 여기서 initializeGL → OpenGLInit (나쁜 드라이버는 여기서 죽음)
    if not hasattr(p.interactor, "grabFramebuffer"):
        save(reason="pyvistaqt 0.13 이상이 필요함 (QOpenGLWidget 판)", stage="old_pyvistaqt")
        return 5
    img = p.interactor.grabFramebuffer()
    c = img.pixelColor(img.width() // 2, img.height() // 2)
    rgb = [c.red(), c.green(), c.blue()]
    vtk_lines = []
    try:
        caps = p.ren_win.ReportCapabilities() or ""
        vtk_lines = [ln.strip() for ln in caps.splitlines() if "string" in ln.lower()][:3]
    except Exception as e:  # noqa: BLE001
        vtk_lines = [f"ReportCapabilities: {e}"]
    ok = is_red(rgb)
    save(ok=ok, stage="done", pixel=rgb, vtk=vtk_lines, reason="" if ok else f"3D 그림이 그려지지 않음 (가운데 색 {rgb})")
    p.close()
    w.close()
    return 0 if ok else 3


# ---------------------------------------------------------------------------
# 부모(본 창) 쪽
# ---------------------------------------------------------------------------
@dataclass
class GlResult:
    ok: bool
    mode: str = "auto"
    reason: str = ""
    info: dict = field(default_factory=dict)
    seconds: float = 0.0
    attempts: list = field(default_factory=list)  # [{mode, ok, reason, code, stage, info, log}]

    def summary(self) -> str:
        if self.ok:
            i = self.info
            v = ".".join(str(x) for x in i.get("version", []))
            soft = " · 소프트웨어 OpenGL(느림)" if "opengl32sw" in str(i.get("module", "")).lower() else ""
            return f"3D 화면 사용: OpenGL {v} {i.get('renderer', '')}{soft}".strip()
        return f"3D 화면 못 씀 → 정지 그림 ({self.reason})"


def probe_command(out: Path) -> tuple[str, list[str]]:
    if getattr(sys, "frozen", False):  # 실행파일: 자기 자신을 시험 모드로 실행
        return sys.executable, ["--gl-probe", str(out)]
    return sys.executable, ["-m", "fpd.gui.gl_check", str(out)]


def _describe_exit(code: int, stage: str, timed_out: bool) -> str:
    if timed_out:
        return f"시험이 {PROBE_TIMEOUT_S:g}초 안에 끝나지 않음 (단계 {stage})"
    if code == -1:
        return "시험 프로세스를 시작하지 못함"
    u = code & 0xFFFFFFFF
    if u == _ACCESS_VIOLATION:
        return f"그래픽 드라이버에서 접근 위반으로 종료 (단계 {stage})"
    return f"시험 프로세스 비정상 종료 (코드 {code}, 단계 {stage})"


class GlProbe(QObject):
    """자식 프로세스로 3D 가능 여부를 시험한다. start() 는 바로 돌아오고, wait() 는 결과까지 기다린다."""

    finished = Signal(object)  # GlResult

    def __init__(self, modes: tuple[str, ...] | None = None, parent=None):
        super().__init__(parent)
        self.modes = modes or (("auto", "desktop") if sys.platform == "win32" else ("auto",))
        self.result: GlResult | None = None
        self._attempts: list[dict] = []
        self._proc = None
        self._mode = ""
        self._out = Path()
        self._handled = False
        self._timed_out = False
        self._t0 = 0.0
        self._proc_t0 = 0.0
        self._dir = Path(tempfile.mkdtemp(prefix="fpd_gl_"))

    @property
    def running(self) -> bool:
        return self._proc is not None and self.result is None

    def start(self) -> None:
        if self._proc is not None or self.result is not None:
            return
        self._t0 = time.time()
        self._next()

    def _next(self) -> None:
        self._mode = self.modes[len(self._attempts)]
        self._out = self._dir / f"probe_{self._mode}.json"
        prog, args = probe_command(self._out)
        proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.remove("FPD_SMOKE_EXIT")
        env.insert("FPD_GL_MODE", self._mode)
        if self._mode != "auto":
            env.insert("QT_OPENGL", self._mode)
        proc.setProcessEnvironment(env)
        proc.setStandardOutputFile(QProcess.nullDevice())
        proc.setStandardErrorFile(QProcess.nullDevice())
        self._proc, self._handled, self._timed_out = proc, False, False
        proc.finished.connect(lambda code, status, pr=proc: self._done(pr, code))
        proc.errorOccurred.connect(lambda err, pr=proc: self._error(pr, err))
        QTimer.singleShot(int(PROBE_TIMEOUT_S * 1000), lambda pr=proc: self._timeout(pr))
        self._proc_t0 = time.time()
        proc.start(prog, args)

    def _timeout(self, proc) -> None:
        if proc is self._proc and proc.state() != QProcess.NotRunning:
            self._timed_out = True
            proc.kill()

    def _error(self, proc, err) -> None:
        if err == QProcess.FailedToStart:
            self._done(proc, -1)

    def _done(self, proc, code: int) -> None:
        if proc is not self._proc or self._handled:
            return
        self._handled = True
        mode, out = self._mode, self._out
        data = {}
        try:
            data = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        log_tail = ""
        try:
            log_tail = "".join(out.with_suffix(".log").read_text(encoding="utf-8", errors="replace").splitlines(True)[-15:])
        except OSError:
            pass
        ok = code == 0 and bool(data.get("ok")) and not self._timed_out
        reason = "" if ok else (data.get("reason") or _describe_exit(code, data.get("stage", "?"), self._timed_out))
        self._attempts.append(
            {"mode": mode, "ok": ok, "reason": reason, "code": code, "stage": data.get("stage"), "info": data.get("info", {}),
             "pixel": data.get("pixel"), "vtk": data.get("vtk"), "seconds": round(time.time() - self._proc_t0, 1),
             "log": log_tail}
        )
        print(f"[3D 시험] {mode}: {'성공' if ok else '실패'} ({time.time() - self._proc_t0:.1f}s) {reason} "
              f"{data.get('info', '')} {data.get('vtk', '')}", file=sys.stderr, flush=True)
        if not ok and log_tail:
            print("[3D 시험 기록]\n" + log_tail, file=sys.stderr, flush=True)
        if not ok and len(self._attempts) < len(self.modes):
            self._next()
            return
        if ok:
            res = GlResult(True, mode, "", data.get("info", {}))
        else:
            res = GlResult(False, mode, " / ".join(f"{MODE_NAMES.get(a['mode'], a['mode'])}: {a['reason']}" for a in self._attempts),
                           data.get("info", {}))
        res.seconds = time.time() - self._t0
        res.attempts = list(self._attempts)
        self.result = res
        shutil.rmtree(self._dir, ignore_errors=True)
        self.finished.emit(res)

    def wait(self) -> GlResult:
        """결과가 나올 때까지 기다린다 (시험마다 최대 PROBE_TIMEOUT_S 초)."""
        self.start()
        while self.result is None:
            proc = self._proc
            if proc.state() != QProcess.NotRunning:
                left = PROBE_TIMEOUT_S - (time.time() - self._proc_t0)
                if not proc.waitForFinished(int(max(left, 0.5) * 1000)) and proc.state() != QProcess.NotRunning:
                    self._timed_out = True
                    proc.kill()
                    proc.waitForFinished(5000)
            QCoreApplication.processEvents()
            if proc is self._proc and not self._handled and proc.state() == QProcess.NotRunning:
                # finished 신호가 오지 않은 경우 (드묾): 직접 처리
                self._done(proc, proc.exitCode() if proc.exitStatus() == QProcess.NormalExit else -2)
        return self.result


_PROBE: GlProbe | None = None
_READY: tuple[bool, str] | None = None


def get_probe() -> GlProbe:
    global _PROBE
    if _PROBE is None:
        _PROBE = GlProbe(parent=QCoreApplication.instance())
    return _PROBE


def ensure_ready() -> tuple[bool, str]:
    """본 창에서 VTK 창을 만들어도 되는지. 처음 부를 때 시험 결과를 기다리고, 이 프로세스의 OpenGL 도 다시 확인한다."""
    global _READY
    if _READY is not None:
        return _READY
    res = get_probe().wait()
    if not res.ok:
        _READY = (False, res.reason)
        return _READY
    if res.mode != "auto":
        os.environ["QT_OPENGL"] = res.mode  # Qt 는 첫 OpenGL 컨텍스트를 만들 때 이 값을 읽는다
    info = qt_gl_info()
    why = gl_too_old(info)
    child_mod = Path(res.info.get("module") or "").name.lower()
    here_mod = Path(info.get("module") or "").name.lower()
    if not why and child_mod != here_mod:
        why = f"시험 프로세스({child_mod})와 본 창({here_mod})의 OpenGL 이 다름"
    if why:
        print(f"[3D] 본 창 OpenGL 확인 실패: {why} {info}", file=sys.stderr, flush=True)
        _READY = (False, why)
        return _READY
    install_symbol_loader_fix()
    print(f"[3D] 본 창 OpenGL: {info}", file=sys.stderr, flush=True)
    _READY = (True, res.summary())
    return _READY


def _reset_for_tests() -> None:
    global _PROBE, _READY
    _PROBE = None
    _READY = None


if __name__ == "__main__":
    child_main(sys.argv[1:])
