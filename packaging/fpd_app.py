"""실행파일(exe) 진입점.

- FingerProsthesisDesigner.exe            → 창 프로그램
- FingerProsthesisDesigner.exe a.yaml     → 창 프로그램 + 입력 불러오기 (--no-3d: 3D 가속 끄기)
- FingerProsthesisDesigner.exe --selftest 폴더 [--render]  → 자체 시험 (종료 코드 0 = 성공)
- FingerProsthesisDesigner.exe --gl-probe 결과.json        → (내부용) 3D 화면 가능 여부 시험
- fpd.exe ...                             → 명령줄 (fpd a-type, fpd selftest ...)

창 모드 exe 는 stdout/stderr 가 없으므로 기록은 %LOCALAPPDATA%\\FingerProsthesisDesigner\\last_run.log 에 남긴다.
"""

from __future__ import annotations

import faulthandler
import os
import sys
import traceback
from pathlib import Path


def _log_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("TEMP") or str(Path.home())
    d = Path(base) / "FingerProsthesisDesigner"
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError:
        d = Path.cwd()
    return d


def _setup_streams() -> Path:
    log_path = _log_dir() / "last_run.log"
    log = open(log_path, "w", encoding="utf-8", errors="replace", buffering=1)
    if sys.stdout is None:
        sys.stdout = log
    if sys.stderr is None:
        sys.stderr = log
    # VTK·OpenGL 등 C 코드에서 죽을 때도 위치를 남긴다
    faulthandler.enable(file=log, all_threads=True)
    return log_path


def _excepthook_gui(log_path: Path):
    def hook(etype, value, tb):
        text = "".join(traceback.format_exception(etype, value, tb))
        try:
            sys.stderr.write(text)
            sys.stderr.flush()
        except Exception:  # noqa: BLE001
            pass
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox

            if QApplication.instance() is not None:
                QMessageBox.critical(None, "예상하지 못한 오류", f"{value}\n\n기록 파일: {log_path}")
        except Exception:  # noqa: BLE001
            pass

    return hook


def main() -> int:
    exe = Path(sys.executable).stem.lower()
    argv = sys.argv[1:]
    if argv and argv[0] == "--gl-probe":
        # 창 프로그램이 띄우는 3D 가능 여부 시험 (자식 프로세스). last_run.log 를 덮어쓰지 않게 먼저 처리
        os.environ.setdefault("QT_API", "pyside6")
        from fpd.gui.gl_check import child_main

        rc = child_main(argv[1:])
        os._exit(int(rc or 0))
    log_path = _setup_streams()
    os.environ.setdefault("QT_API", "pyside6")  # pyvistaqt(qtpy) 가 PySide6 를 쓰게

    if exe == "fpd" or (argv and argv[0] == "--cli"):
        if argv and argv[0] == "--cli":
            argv = argv[1:]
        from fpd.cli import main as cli_main

        return cli_main(argv)

    if argv and argv[0] == "--selftest":
        rest = argv[1:]
        out = next((a for a in rest if not a.startswith("-")), "fpd_selftest")
        from fpd.selftest import run_selftest

        return run_selftest(Path(out), render="--render" in rest)

    sys.excepthook = _excepthook_gui(log_path)
    from fpd.gui.app import main as gui_main

    rc = gui_main(argv)
    # 창을 닫은 뒤 파이썬 인터프리터 정리 단계에서 VTK·Qt 객체가 정해지지 않은 순서로 지워지며
    # Windows 에서 접근 위반으로 죽는 경우가 있다. 저장할 것은 이미 다 저장했으므로 바로 끝낸다.
    print(f"창 프로그램 종료 (코드 {rc})", file=sys.stderr, flush=True)
    smoke = os.environ.get("FPD_SMOKE_EXIT")
    if smoke:
        with open(smoke, "a", encoding="utf-8") as fh:
            fh.write(f"main_returned={rc}\n")
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os._exit(int(rc or 0))


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    sys.exit(main())
