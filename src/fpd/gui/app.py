"""맞춤형 손가락 의수 설계 — 창 프로그램.

흐름: 치수 입력 → 1. 링크 설계(최적화) → 2. 3D 모델(간섭 검사, 자세 슬라이더) → 3. FEM → 결과 저장.
오래 걸리는 계산은 작업 스레드에서 돌려 창이 멈추지 않게 한다.
3D 화면(VTK/OpenGL)을 못 쓰는 PC 에서는 matplotlib 정지 그림으로 대신 보여 준다.
"""

from __future__ import annotations

import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtGui import QAction, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..config import ATypeConfig, ConfigError, config_from_dict, default_config, load_config
from ..measurements import DIMENSIONS, input_warnings
from . import gl_check

APP_TITLE = "맞춤형 손가락 의수 설계 (A형)"

# 부품 치수 프리셋. 기본 설계(기본 치수)에서 FEM 으로 확인한 값 (docs/statics_fem.md 의 비교표).
PART_PRESETS = (
    ("기능형 표준 — FDM PLA 20 N, 전체 폭 34 mm",
     dict(pin_diameter_mm=3.0, link_width_mm=7.0, link_thickness_mm=2.0, plate_thickness_mm=2.0, edge_margin_mm=3.0)),
    ("작업형 보강 — SLS PA12 50 N, 전체 폭 40 mm",
     dict(pin_diameter_mm=3.0, link_width_mm=8.0, link_thickness_mm=3.0, plate_thickness_mm=3.0, edge_margin_mm=3.0)),
)


def asset_path(name: str) -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    for p in (base / "fpd" / "assets" / name, Path(__file__).resolve().parents[1] / "assets" / name):
        if p.exists():
            return p
    return Path(__file__).resolve().parents[1] / "assets" / name


# ---------------------------------------------------------------------------
# 작업 스레드
# ---------------------------------------------------------------------------
class Worker(QObject):
    """작업 스레드에서 fn(progress) 를 실행한다."""

    progress = Signal(str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    @Slot()
    def run(self):
        try:
            self.done.emit(self.fn(self.progress.emit))
        except Exception:  # noqa: BLE001
            self.failed.emit(traceback.format_exc())


class _Relay(QObject):
    """주 스레드에 사는 수신 객체. 작업 스레드 신호를 큐 연결로 받아 화면 갱신을 주 스레드에서 하게 한다.
    (람다를 바로 연결하면 PySide 버전에 따라 작업 스레드에서 실행될 수 있어 위젯 조작이 위험하다.)"""

    def __init__(self, on_progress, on_done, on_failed, parent):
        super().__init__(parent)
        self._p, self._d, self._f = on_progress, on_done, on_failed

    @Slot(str)
    def progress(self, m):
        self._p(m)

    @Slot(object)
    def done(self, r):
        self._d(r)

    @Slot(str)
    def failed(self, tb):
        self._f(tb)


# ---------------------------------------------------------------------------
# 입력 패널
# ---------------------------------------------------------------------------
def _spin(lo, hi, val, step=0.5, dec=1, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    s.setKeyboardTracking(False)
    return s


class InputPanel(QWidget):
    def __init__(self, cfg: ATypeConfig, parent=None):
        super().__init__(parent)
        self.base = cfg
        lay = QVBoxLayout(self)

        g = QGroupBox("손가락 치수 (★ = A형 계산에 사용, 실측 해제 = 기본값)")
        gl = QVBoxLayout(g)
        self.table = QTableWidget(len(DIMENSIONS), 4)
        self.table.setHorizontalHeaderLabels(["번호", "항목", "값 [mm]", "실측"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.spins, self.checks = {}, {}
        for i, d in enumerate(DIMENSIONS):
            it = QTableWidgetItem(("★ " if d.a_type else "") + d.code)
            it.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(i, 0, it)
            nm = QTableWidgetItem(d.name)
            nm.setFlags(Qt.ItemIsEnabled)
            nm.setToolTip(f"{d.side} · {d.tool}\n{d.how}\n쓰는 곳: {d.used_for}")
            self.table.setItem(i, 1, nm)
            sp = _spin(1.0, 150.0, 10.0, dec=2)
            self.table.setCellWidget(i, 2, sp)
            cb = QCheckBox()
            self.table.setCellWidget(i, 3, cb)
            self.spins[d.field], self.checks[d.field] = sp, cb
        self.table.resizeColumnsToContents()
        self.table.setMinimumHeight(330)
        gl.addWidget(self.table)
        lay.addWidget(g)

        g2 = QGroupBox("운동 범위 · 목표")
        f2 = QFormLayout(g2)
        self.pip_min = _spin(-20, 60, 0, 5, 0, "°")
        self.pip_max = _spin(30, 130, 100, 5, 0, "°")
        self.ratio = _spin(0.1, 1.5, 0.6667, 0.05, 4)
        self.tol = _spin(0.5, 20, 5, 0.5, 1, "°")
        f2.addRow("PIP 최소 굽힘", self.pip_min)
        f2.addRow("PIP 최대 굽힘", self.pip_max)
        f2.addRow("목표 DIP / PIP 비", self.ratio)
        f2.addRow("허용 오차 ±", self.tol)
        lay.addWidget(g2)

        g3 = QGroupBox("부품 치수 · 강도")
        f3 = QFormLayout(g3)
        self.preset = QComboBox()
        self.preset.addItems([p[0] for p in PART_PRESETS] + ["직접 입력"])
        self.preset.setToolTip("커플러·끝마디 FEM 안전계수 2 이상인 부품 치수 묶음 (근위 링·중간 소켓은 부족: docs/statics_fem.md)")
        self.preset.activated.connect(self._apply_preset)
        f3.addRow("프리셋", self.preset)
        self.pin = _spin(1.0, 5.0, 2.0, 0.5, 1, " mm")
        self.link_w = _spin(3.0, 12.0, 5.0, 0.5, 1, " mm")
        self.link_t = _spin(1.0, 6.0, 2.0, 0.5, 1, " mm")
        self.plate_t = _spin(1.0, 6.0, 2.0, 0.5, 1, " mm")
        self.sf = _spin(1.0, 5.0, 2.0, 0.1, 1)
        f3.addRow("핀 지름", self.pin)
        f3.addRow("커플러 폭", self.link_w)
        f3.addRow("커플러 두께", self.link_t)
        f3.addRow("옆판 두께", self.plate_t)
        f3.addRow("목표 안전계수", self.sf)
        for w in (self.pin, self.link_w, self.link_t, self.plate_t):
            w.valueChanged.connect(self._sync_preset)
        lay.addWidget(g3)

        g4 = QGroupBox("계산")
        f4 = QFormLayout(g4)
        self.speed = QComboBox()
        self.speed.addItems(["빠르게 (약 30초~1분, 확인용)", "보통 (수 분, 결과용)"])
        f4.addRow("최적화", self.speed)
        lay.addWidget(g4)
        lay.addStretch(1)
        self.load(cfg)

    def _apply_preset(self, i: int):
        if i < len(PART_PRESETS):
            vals = PART_PRESETS[i][1]
            for w, k in ((self.pin, "pin_diameter_mm"), (self.link_w, "link_width_mm"), (self.link_t, "link_thickness_mm"),
                         (self.plate_t, "plate_thickness_mm")):
                w.blockSignals(True)
                w.setValue(vals[k])
                w.blockSignals(False)
            self.edge_margin = vals["edge_margin_mm"]

    def _sync_preset(self, *_):
        cur = {"pin_diameter_mm": self.pin.value(), "link_width_mm": self.link_w.value(),
               "link_thickness_mm": self.link_t.value(), "plate_thickness_mm": self.plate_t.value(),
               "edge_margin_mm": self.edge_margin}
        idx = next((i for i, (_, v) in enumerate(PART_PRESETS) if all(abs(v[k] - cur[k]) < 1e-9 for k in v)), len(PART_PRESETS))
        self.preset.setCurrentIndex(idx)

    def load(self, cfg: ATypeConfig):
        self.base = cfg
        self.edge_margin = cfg.parts.edge_margin_mm  # 화면에 칸은 없지만 프리셋이 바꾼다
        defaulted = set(cfg.defaulted_finger_fields)
        for d in DIMENSIONS:
            self.spins[d.field].setValue(getattr(cfg.finger, d.field))
            self.checks[d.field].setChecked(d.field not in defaulted)
        self.pip_min.setValue(cfg.motion.pip_min_deg)
        self.pip_max.setValue(cfg.motion.pip_max_deg)
        self.ratio.setValue(cfg.target.ratio)
        self.ratio.setEnabled(cfg.target.mode == "ratio")
        self.ratio.setToolTip("" if cfg.target.mode == "ratio" else "입력 YAML 이 표(table) 목표를 쓰므로 이 값은 쓰지 않습니다")
        self.tol.setValue(cfg.target.tolerance_deg)
        self.pin.setValue(cfg.parts.pin_diameter_mm)
        self.link_w.setValue(cfg.parts.link_width_mm)
        self.link_t.setValue(cfg.parts.link_thickness_mm)
        self.plate_t.setValue(cfg.parts.plate_thickness_mm)
        self.sf.setValue(cfg.analysis.required_safety_factor)
        self._sync_preset()

    def config(self) -> ATypeConfig:
        d = self.base.to_dict()
        for dim in DIMENSIONS:
            d["finger"][dim.field] = float(self.spins[dim.field].value())
        d["defaulted_finger_fields"] = [k for k, cb in self.checks.items() if not cb.isChecked()]
        d["motion"].update(pip_min_deg=self.pip_min.value(), pip_max_deg=self.pip_max.value())
        d["target"].update(ratio=self.ratio.value(), tolerance_deg=self.tol.value())
        d["parts"].update(
            pin_diameter_mm=self.pin.value(),
            link_width_mm=self.link_w.value(),
            link_thickness_mm=self.link_t.value(),
            plate_thickness_mm=self.plate_t.value(),
            edge_margin_mm=self.edge_margin,
        )
        d["analysis"]["required_safety_factor"] = self.sf.value()
        cfg = config_from_dict(d)
        if self.speed.currentIndex() == 0:
            from ..pipeline import quick_config

            cfg = quick_config(cfg)
        return cfg


class ImageView(QLabel):
    """창 폭에 맞춰 비율을 지키며 줄여 보여 주는 그림."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self._pm: QPixmap | None = None
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(200, 150)

    def set_image(self, path) -> None:
        pm = QPixmap(str(path))
        self._pm = None if pm.isNull() else pm
        self._rescale()

    def resizeEvent(self, ev):  # noqa: N802
        super().resizeEvent(ev)
        self._rescale()

    def _rescale(self):
        if self._pm is not None:
            self.setPixmap(self._pm.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


# ---------------------------------------------------------------------------
# 3D 화면 (VTK 를 못 쓰면 matplotlib 그림)
# ---------------------------------------------------------------------------
class View3D(QWidget):
    """3D 화면. VTK 창(QtInteractor)은 처음 그릴 때 만든다 (시작을 빠르게, 안 쓰는 탭의 OpenGL 창을 만들지 않게).
    OpenGL 을 못 쓰면 같은 자리에 matplotlib 정지 그림(fallback)을 보여 준다."""

    def __init__(self, enable_3d: bool, parent=None):
        super().__init__(parent)
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self.plotter = None
        self.reason = ""
        self._want_3d = bool(enable_3d and os.environ.get("FPD_NO_3D") != "1")
        if not self._want_3d:
            self.reason = "3D 화면 꺼짐 (--no-3d)"
        self.fallback = ImageView("")
        self.fallback.setWordWrap(True)
        self.fallback.setMinimumSize(400, 300)
        self._lay.addWidget(self.fallback)

    @property
    def uses_3d(self) -> bool:
        return self.ensure() is not None

    def ensure(self):
        """VTK 창을 (필요하면 만들어) 돌려준다. 못 쓰면 None (정지 그림 모드)."""
        if self.plotter is not None or not self._want_3d:
            return self.plotter
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            ok, why = gl_check.ensure_ready()  # 별도 프로세스에서 먼저 시험한 결과 (보통 시작 직후 끝나 있음)
        finally:
            QApplication.restoreOverrideCursor()
        if not ok:
            self.reason = f"이 PC 에서 3D 가속 화면(OpenGL 3.2 이상)을 쓸 수 없어 정지 그림으로 보여 줍니다 ({why})"
        else:
            try:
                from pyvistaqt import QtInteractor

                self.plotter = QtInteractor(self)
                self.plotter.set_background("white")
                self.fallback.hide()
                self._lay.addWidget(self.plotter.interactor)
            except Exception as e:  # noqa: BLE001
                self.reason = f"3D 화면을 열 수 없어 정지 그림으로 보여 줍니다 ({e.__class__.__name__}: {e})"
                self.plotter = None
        if self.plotter is None:
            self._want_3d = False
            self.fallback.setText(self.reason)
        return self.plotter

    def close_plotter(self):
        """창을 닫기 전에 VTK 렌더 창을 먼저 정리한다 (Windows 에서 Qt 가 먼저 사라지면 종료 때 비정상 종료)."""
        if self.plotter is not None:
            try:
                self.plotter.close()
            finally:
                self.plotter = None


def _mpl_surface(tris_xyz: list[np.ndarray], colors: list, path: Path, title: str, cbar=None) -> Path:
    """VTK 를 못 쓸 때의 정지 그림. 모델 좌표 (x 길이, y 손등, z 옆) → 그림 (x, z, y) 로 바꿔 손등이 위로 오게 한다.
    matplotlib 은 깊이 정렬이 단순해서 겹친 부품의 앞뒤가 틀려 보일 수 있다 (확인용)."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    from ..plotting import _plt

    plt = _plt()
    fig = plt.figure(figsize=(8, 6), dpi=110)
    ax = fig.add_subplot(projection="3d")
    allv = []
    for tri, col in zip(tris_xyz, colors):
        t = tri[..., [0, 2, 1]]
        ax.add_collection3d(Poly3DCollection(t, facecolors=col, edgecolor="none", linewidths=0, shade=True))
        allv.append(t.reshape(-1, 3))
    allv = np.vstack(allv)
    c = 0.5 * (allv.max(axis=0) + allv.min(axis=0))
    r = (allv.max(axis=0) - allv.min(axis=0)).max() / 2
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=20, azim=-75)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("z [mm]")
    ax.set_zlabel("y [mm]")
    ax.set_title(title)
    if cbar is not None:
        fig.colorbar(cbar, ax=ax, shrink=0.7, label="von Mises [MPa]")
    fig.savefig(path)
    plt.close(fig)
    return path


def _boundary_faces(tets: np.ndarray) -> np.ndarray:
    """사면체 메쉬의 겉면 삼각형 (한 번만 나오는 면)."""
    f = np.vstack([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]])
    key = np.sort(f, axis=1)
    _, idx, cnt = np.unique(key, axis=0, return_index=True, return_counts=True)
    return f[idx[cnt == 1]]


# ---------------------------------------------------------------------------
# 메인 창
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self, cfg: ATypeConfig | None = None, enable_3d: bool = True):
        super().__init__()
        self.setWindowTitle(f"{APP_TITLE}  v{__version__}")
        self.resize(1500, 950)
        self.cfg = cfg or default_config()
        self.res = None
        self.bundle = None
        self.cad_meshes = None  # [(name, verts, tris, frame, color)]
        self.fem_results = []
        self._jobs = []  # (QThread, Worker, _Relay) 실행 중 작업
        self._actors = {}
        self._tmp = Path(tempfile.mkdtemp(prefix="fpd_gui_"))

        # 왼쪽: 입력 + 버튼
        self.panel = InputPanel(self.cfg)
        btns = QWidget()
        bl = QVBoxLayout(btns)
        self.b_design = QPushButton("1. 링크 설계")
        self.cand_box = QComboBox()
        self.cand_box.setEnabled(False)
        self.b_cad = QPushButton("2. 3D 모델 · 간섭 검사")
        self.fem_case = QComboBox()
        self.fem_case.addItems(["두 하중 모두 (기능형 20 N + 작업형 50 N)", "기능형 20 N (FDM PLA)", "작업형 50 N (SLS PA12)"])
        self.b_fem = QPushButton("3. 강도 FEM (부품 4개)")
        self.b_save = QPushButton("결과 저장 (보고서·STL·STEP·FEM)")
        for b in (self.b_design, self.b_cad, self.b_fem, self.b_save):
            b.setMinimumHeight(34)
        bl.addWidget(self.b_design)
        bl.addWidget(QLabel("설계안 선택"))
        bl.addWidget(self.cand_box)
        bl.addWidget(self.b_cad)
        bl.addWidget(self.fem_case)
        bl.addWidget(self.b_fem)
        bl.addWidget(self.b_save)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.addWidget(btns)
        ll.addWidget(self.panel)
        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(430)

        # 가운데: 탭
        self.tabs = QTabWidget()
        self.summary = QTextBrowser()
        self.summary.setOpenExternalLinks(True)
        self.plot_label = ImageView("설계를 실행하면 그래프가 여기에 나옵니다.")
        sp = QSplitter(Qt.Vertical)
        sp.addWidget(self.summary)
        sp.addWidget(self.plot_label)
        sp.setSizes([380, 520])
        self.tabs.addTab(sp, "설계 결과")

        t3 = QWidget()
        l3 = QVBoxLayout(t3)
        self.view3d = View3D(enable_3d)
        row = QHBoxLayout()
        self.pip_slider = QSlider(Qt.Horizontal)
        self.pip_slider.setRange(0, 100)
        self.pip_slider.setEnabled(False)
        self.pip_label = QLabel("PIP —°")
        self.pip_label.setMinimumWidth(160)
        row.addWidget(QLabel("자세 (PIP 굽힘)"))
        row.addWidget(self.pip_slider, 1)
        row.addWidget(self.pip_label)
        self.cad_info = QLabel("2번 버튼으로 3D 모델을 만드세요.")
        self.cad_info.setWordWrap(True)
        l3.addWidget(self.view3d, 1)
        l3.addLayout(row)
        l3.addWidget(self.cad_info)
        self.tabs.addTab(t3, "3D 보기")

        t4 = QWidget()
        l4 = QVBoxLayout(t4)
        sp4 = QSplitter(Qt.Vertical)
        top = QWidget()
        tl = QVBoxLayout(top)
        self.st_case = QComboBox()
        tl.addWidget(self.st_case)
        self.st_table = QTableWidget(0, 7)
        self.st_table.setHorizontalHeaderLabels(["부품", "파손 형태", "식", "값", "허용", "안전계수", "판정"])
        self.st_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.st_table.horizontalHeader().setStretchLastSection(True)
        tl.addWidget(self.st_table)
        sp4.addWidget(top)
        bottom = QWidget()
        bl4 = QVBoxLayout(bottom)
        self.fem_sel = QComboBox()
        self.fem_sel.setEnabled(False)
        bl4.addWidget(self.fem_sel)
        self.viewfem = View3D(enable_3d)
        bl4.addWidget(self.viewfem, 1)
        self.fem_info = QLabel("3번 버튼으로 FEM 을 실행하세요. (부품·하중 경우마다 1~3분, PC 에 따라 다름)")
        self.fem_info.setWordWrap(True)
        bl4.addWidget(self.fem_info)
        sp4.addWidget(bottom)
        sp4.setSizes([330, 600])
        l4.addWidget(sp4)
        self.tabs.addTab(t4, "강도 · FEM")

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.tabs.addTab(self.log, "기록")

        split = QSplitter(Qt.Horizontal)
        split.addWidget(scroll)
        split.addWidget(self.tabs)
        split.setSizes([460, 1040])
        self.setCentralWidget(split)

        self.busy = QProgressBar()
        self.busy.setMaximumWidth(200)
        self.busy.setRange(0, 0)
        self.busy.hide()
        self.statusBar().addPermanentWidget(self.busy)

        self._menus()
        self.b_design.clicked.connect(self.on_design)
        self.cand_box.currentIndexChanged.connect(self.on_candidate)
        self.b_cad.clicked.connect(self.on_cad)
        self.b_fem.clicked.connect(self.on_fem)
        self.b_save.clicked.connect(self.on_save)
        self.pip_slider.valueChanged.connect(self.on_pose)
        self.st_case.currentIndexChanged.connect(self.show_strength_table)
        self.fem_sel.currentIndexChanged.connect(self.show_fem)
        self._set_enabled()
        self.say(f"{APP_TITLE} v{__version__} 시작")
        for w in (self.view3d.reason, self.viewfem.reason):
            if w:
                self.say(w)
                break

    # --- 메뉴 ------------------------------------------------------------
    def _menus(self):
        m = self.menuBar().addMenu("파일")
        a = QAction("입력 YAML 열기...", self)
        a.triggered.connect(self.on_open)
        m.addAction(a)
        a = QAction("입력 YAML 저장...", self)
        a.triggered.connect(self.on_save_yaml)
        m.addAction(a)
        m.addSeparator()
        a = QAction("끝내기", self)
        a.triggered.connect(self.close)
        m.addAction(a)
        h = self.menuBar().addMenu("도움말")
        a = QAction("치수 재는 법 (그림)", self)
        a.triggered.connect(self.on_guide)
        h.addAction(a)
        a = QAction("프로그램 정보", self)
        a.triggered.connect(self.on_about)
        h.addAction(a)

    # --- 공통 ------------------------------------------------------------
    def say(self, msg: str):
        self.log.appendPlainText(msg)
        self.statusBar().showMessage(msg, 8000)

    def _set_enabled(self, running: bool = False):
        has_c = bool(self.res and self.res.candidates)
        self.b_design.setEnabled(not running)
        self.b_cad.setEnabled(not running and has_c)
        self.b_fem.setEnabled(not running and has_c)
        self.b_save.setEnabled(not running and has_c)
        self.cand_box.setEnabled(not running and has_c)
        self.busy.setVisible(running)

    def _run(self, fn, on_done, title: str):
        self._set_enabled(True)
        self.say(f"▶ {title}")
        th = QThread(self)
        wk = Worker(fn)
        wk.moveToThread(th)

        def finish():
            th.quit()
            th.wait()
            self._set_enabled(False)
            self._jobs = [j for j in self._jobs if j[0] is not th]

        def ok(r):
            finish()
            try:
                on_done(r)
                self.say(f"✔ {title} 완료")
            except Exception:  # noqa: BLE001
                self._error(traceback.format_exc())

        def bad(tb):
            finish()
            self._error(tb)

        relay = _Relay(self.say, ok, bad, self)
        th.started.connect(wk.run)
        wk.progress.connect(relay.progress)
        wk.done.connect(relay.done)
        wk.failed.connect(relay.failed)
        # th·relay 는 deleteLater 로 지우지 않는다: 창(부모)이 파이썬 GC 로 지워지는 순간과 겹치면 같은 객체를 두 번 지워
        # 죽는다 (시험에서 재현됨). 작업 하나에 작은 객체 2개라 창이 닫힐 때 부모와 함께 지워지게 둔다.
        self._jobs.append((th, wk, relay))
        th.start()

    def is_busy(self) -> bool:
        return bool(self._jobs)

    def _error(self, tb: str):
        self.say(tb)
        last = tb.strip().splitlines()[-1] if tb.strip() else tb
        QMessageBox.warning(self, "오류", f"작업 중 오류가 났습니다.\n\n{last}\n\n자세한 내용은 '기록' 탭을 보세요.")

    def current_candidate(self):
        if not self.res or not self.res.candidates:
            return None
        i = max(self.cand_box.currentIndex(), 0)
        return self.res.candidates[min(i, len(self.res.candidates) - 1)]

    # --- 1. 설계 -----------------------------------------------------------
    def on_design(self):
        try:
            cfg = self.panel.config()
        except ConfigError as e:
            QMessageBox.warning(self, "입력 오류", str(e))
            return
        self.cfg = cfg
        for w in input_warnings(cfg):
            self.say(f"[입력 확인] {w}")
        from ..pipeline import run_design

        self._run(lambda say: run_design(cfg, progress=say), self._design_done, "링크 설계 (차분진화 → 넬더-미드)")

    def _design_done(self, res):
        from ..plotting import plot_summary

        self.res = res
        self.cad_meshes = None
        self.fem_results = []
        self.cand_box.blockSignals(True)
        self.cand_box.clear()
        for c in res.candidates:
            ev = c.evaluation
            self.cand_box.addItem(f"{c.rank}안 [{c.mode}] 최대 오차 {ev.max_abs_error_deg:.2f}°, 전달각 {ev.min_transmission_deg:.0f}°")
        self.cand_box.blockSignals(False)
        if res.candidates:
            png = plot_summary(self.cfg, res.candidates, self._tmp / "summary.png")
            self.plot_label.set_image(png)
        else:
            self.plot_label.setText("제약을 만족하는 설계안이 없습니다. 치수·제약을 확인하세요.")
        self._set_enabled(False)
        self.on_candidate()

    def on_candidate(self):
        c = self.current_candidate()
        if c is None:
            self.summary.setHtml(self._summary_html(None))
            return
        from ..pipeline import DesignBundle, run_strength

        self.bundle = DesignBundle(self.cfg, c, run_strength(self.cfg, c))
        self.cad_meshes = None
        self.fem_results = []
        self._clear_views()
        self.summary.setHtml(self._summary_html(c))
        self._fill_strength_cases()

    def _fill_strength_cases(self):
        self.st_case.blockSignals(True)
        self.st_case.clear()
        for r in self.bundle.strength:
            self.st_case.addItem(f"{r.load_case.name} — 최소 안전계수 {r.min_safety_factor:.2f} ({'OK' if r.ok else '부족'})")
        self.st_case.blockSignals(False)
        self.show_strength_table()

    def _summary_html(self, c) -> str:
        res = self.res
        if res is None:
            return "<p>설계 전</p>"
        h = [f"<h2>링크 설계 결과</h2><p>계산 {res.elapsed_s:.0f}초, 평가 {res.n_evaluations:,}회</p>"]
        if res.warnings:
            h.append("<h3>⚠ 확인할 점</h3><ul>" + "".join(f"<li>{w}</li>" for w in res.warnings) + "</ul>")
        if c is not None:
            ev, d = c.evaluation, c.design
            h.append(f"<h3>{c.rank}안 ({c.mode}, {c.family})</h3><table border=1 cellspacing=0 cellpadding=4>")
            rows = [
                ("DIP 오차 RMS / 최대", f"{ev.rms_error_deg:.2f}° / {ev.max_abs_error_deg:.2f}°"),
                ("최소 전달각", f"{ev.min_transmission_deg:.1f}°"),
                ("링크 a / b / c / d", f"{d.a:.2f} / {d.b:.2f} / {d.c:.2f} / {d.d:.2f} mm"),
                ("크랭크 핀 A (PIP 기준)", f"({d.crank_pin[0]:.2f}, {d.crank_pin[1]:.2f}) mm"),
                ("로커 핀 B (DIP 기준)", f"({d.rocker_pin[0]:.2f}, {d.rocker_pin[1]:.2f}) mm"),
                ("공차 σ 에서 ±허용 만족", f"{c.robustness.get('within_tolerance_rate', float('nan')) * 100:.0f}% "
                 f"(커플러 조절 시 {c.robustness.get('adjusted_within_tolerance_rate', float('nan')) * 100:.0f}%)"),
            ]
            if self.bundle:
                for r in self.bundle.strength:
                    rows.append((f"강도 {r.load_case.name}", f"커플러 {r.max_coupler_force_n:.0f} N, PIP 토크 {r.max_pip_torque_nmm / 1000:.2f} N·m, "
                                 f"최소 안전계수 <b>{r.min_safety_factor:.2f}</b> ({r.critical.part} · {r.critical.mode})"))
            h.extend(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows)
            h.append("</table>")
        return "".join(h)

    def show_strength_table(self):
        if not self.bundle:
            return
        r = self.bundle.strength[max(self.st_case.currentIndex(), 0)]
        items = sorted(r.items, key=lambda i: i.safety_factor)
        self.st_table.setRowCount(len(items))
        for k, i in enumerate(items):
            ok = i.safety_factor >= r.required_sf
            vals = [i.part, i.mode, i.formula, f"{i.value:.2f} {i.unit}", f"{i.allowable:.1f} {i.unit}", f"{i.safety_factor:.2f}", "OK" if ok else "부족"]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if not ok:
                    it.setForeground(Qt.red)
                self.st_table.setItem(k, j, it)

    # --- 2. 3D -------------------------------------------------------------
    def _sync_parts(self) -> bool:
        """입력 칸의 부품 치수·안전계수를 반영한다 (링크 설계는 부품 치수와 무관하므로 다시 안 해도 됨).
        손가락 치수·운동 범위가 설계 때와 다르면 경고만 한다. 바뀌었으면 True."""
        try:
            now = self.panel.config()
        except ConfigError as e:
            QMessageBox.warning(self, "입력 오류", str(e))
            raise
        if (now.finger, now.motion, now.target, now.design) != (self.cfg.finger, self.cfg.motion, self.cfg.target, self.cfg.design):
            self.say("[확인] 손가락 치수·운동 범위가 링크 설계 때와 다릅니다. 반영하려면 '1. 링크 설계' 를 다시 실행하세요 (지금은 설계 때 값 사용).")
        if (now.parts, now.analysis) == (self.cfg.parts, self.cfg.analysis):
            return False
        import dataclasses

        from ..pipeline import run_strength

        self.cfg = dataclasses.replace(self.cfg, parts=now.parts, analysis=now.analysis).validate()
        self.bundle = type(self.bundle)(self.cfg, self.bundle.candidate, run_strength(self.cfg, self.bundle.candidate))
        self.cad_meshes = None
        self.fem_results = []
        self._clear_views()
        self.summary.setHtml(self._summary_html(self.bundle.candidate))
        self._fill_strength_cases()
        self.say("부품 치수가 바뀌어 강도 해석식을 다시 계산했습니다.")
        return True

    def on_cad(self):
        try:
            self._sync_parts()
        except ConfigError:
            return
        c = self.current_candidate()
        cfg = self.cfg

        def job(say):
            from ..cad.type_a import PART_COLORS, tessellate
            from ..pipeline import run_cad

            cad = run_cad(cfg, c, progress=say)
            say("화면용 삼각형 만드는 중...")
            meshes = []
            for k, (shp, fr) in cad.model.parts.items():
                v, t = tessellate(shp, 0.08, 0.25)
                key = next((p for p in PART_COLORS if k.startswith(p)), "핀")
                meshes.append((k, v, t, fr, PART_COLORS[key]))
            for k, shp, fr in cad.model.pins:
                v, t = tessellate(shp, 0.05, 0.3)
                meshes.append((k, v, t, fr, PART_COLORS["핀"]))
            return cad, meshes

        self._run(job, self._cad_done, "3D 모델")

    def _cad_done(self, out):
        cad, meshes = out
        self.bundle.cad = cad
        self.cad_meshes = meshes
        cfg = self.cfg
        self.pip_slider.blockSignals(True)
        self.pip_slider.setRange(int(round(cfg.motion.pip_min_deg)), int(round(cfg.motion.pip_max_deg)))
        self.pip_slider.setValue(int(round(cfg.motion.pip_min_deg)))
        self.pip_slider.blockSignals(False)
        self.pip_slider.setEnabled(True)
        # 정지 그림 모드는 한 장 그리는 데 1초 가까이 걸리므로 슬라이더를 놓을 때만 다시 그린다
        p = self.view3d.ensure()
        self.pip_slider.setTracking(p is not None)
        if p is None and self.view3d.reason:
            self.say(self.view3d.reason)
        self._actors = {}
        if p is not None:
            import pyvista as pv

            p.clear()
            for name, v, t, fr, color in meshes:
                faces = np.hstack([np.full((len(t), 1), 3), t]).ravel()
                self._actors[name] = (p.add_mesh(pv.PolyData(v, faces), color=color, smooth_shading=True, name=name), fr)
            p.add_axes()
        self.on_pose(self.pip_slider.value())
        if p is not None:
            p.view_vector((0.55, 0.45, 1.0), viewup=(0, 1, 0))
            p.reset_camera()
        msg = [f"전체 폭 {cad.total_width_mm:.1f} mm (PIP 관절 폭 {cfg.finger.pip_width:g} mm)"]
        from ..statics.materials import LOAD_CASES

        msg.append(" / ".join(f"{lc.material.name} 약 {cad.mass_g(lc.material.density_g_cm3):.1f} g" for lc in LOAD_CASES))
        if cad.interference:
            msg.append("⚠ 겹침: " + "; ".join(f"PIP {h.pip_deg:.0f}° {h.pair[0]}↔{h.pair[1]} {h.volume_mm3:.1f} mm³" for h in cad.interference))
        else:
            msg.append("부품 겹침 없음")
        self.cad_info.setText("  ·  ".join(msg))
        self.tabs.setCurrentIndex(1)

    def on_pose(self, val):
        if not self.cad_meshes:
            return
        from ..cad.type_a import frame_matrices

        c = self.current_candidate()
        try:
            mats = frame_matrices(c.design, self.cfg, float(val))
        except ValueError as e:
            self.pip_label.setText(str(e))
            return
        self.pip_label.setText(f"PIP {val:.0f}° → DIP {mats['dip_deg']:.1f}°")
        p = self.view3d.plotter
        if p is not None:
            for name, (actor, fr) in self._actors.items():
                actor.user_matrix = mats[fr]
            p.render()
        else:
            tris, cols = [], []
            for _, v, t, fr, col in self.cad_meshes:
                vh = (np.c_[v, np.ones(len(v))] @ mats[fr].T)[:, :3]
                tris.append(vh[t])
                cols.append(col)
            path = _mpl_surface(tris, cols, self._tmp / "pose.png", f"PIP {val:.0f} deg")
            self.view3d.fallback.set_image(path)

    # --- 3. FEM ------------------------------------------------------------
    def on_fem(self):
        from ..statics.materials import LOAD_CASES

        try:
            self._sync_parts()
        except ConfigError:
            return
        c = self.current_candidate()
        cfg = self.cfg
        cases = {0: LOAD_CASES, 1: LOAD_CASES[:1], 2: LOAD_CASES[1:]}[self.fem_case.currentIndex()]

        def job(say):
            from ..pipeline import run_fem

            return run_fem(cfg, c, load_cases=tuple(cases), progress=say)

        self._run(job, self._fem_done, "FEM 강도 해석")

    def _fem_done(self, results):
        self.fem_results = results
        self.bundle.fem = results
        self.fem_sel.blockSignals(True)
        self.fem_sel.clear()
        for pf in results:
            self.fem_sel.addItem(
                f"{pf.part} — {pf.load_case.name}: 최대 {pf.result.max_von_mises:.1f} MPa, 안전계수 {pf.safety_factor:.2f} ({'OK' if pf.ok else '부족'})"
            )
        self.fem_sel.blockSignals(False)
        self.fem_sel.setEnabled(True)
        self.tabs.setCurrentIndex(2)
        self.show_fem()

    def show_fem(self):
        if not self.fem_results:
            return
        pf = self.fem_results[max(self.fem_sel.currentIndex(), 0)]
        r = pf.result
        strength = pf.material.strength_mpa
        p = self.viewfem.ensure()
        if p is not None:
            import pyvista as pv

            cells = np.hstack([np.full((len(r.tets), 1), 4), r.tets]).ravel()
            grid = pv.UnstructuredGrid(cells, np.full(len(r.tets), 10, dtype=np.uint8), r.points)
            grid.point_data["von Mises [MPa]"] = r.von_mises
            p.clear()
            p.add_mesh(grid, scalars="von Mises [MPa]", cmap="turbo", clim=(0.0, strength), smooth_shading=False,
                       scalar_bar_args={"title": "von Mises [MPa]", "fmt": "%.0f"})
            p.add_point_labels(np.asarray([r.max_von_mises_point]), [f"max {r.max_von_mises:.1f} MPa"], point_size=14,
                               point_color="black", font_size=14, always_visible=True, shape_opacity=0.7)
            p.add_axes()
            p.view_vector((0.4, 0.5, 1.0), viewup=(0, 1, 0))
            p.reset_camera()
            p.render()
        else:
            import matplotlib.cm as cm
            import matplotlib.colors as mcolors

            faces = _boundary_faces(r.tets)
            norm = mcolors.Normalize(0.0, strength)
            sm = cm.ScalarMappable(norm=norm, cmap="turbo")
            path = _mpl_surface([r.points[faces]], [sm.to_rgba(r.von_mises[faces].mean(axis=1))], self._tmp / "fem.png",
                                f"{pf.load_case.key}: max {r.max_von_mises:.1f} MPa", cbar=sm)
            self.viewfem.fallback.set_image(path)
        self.fem_info.setText(
            f"{pf.part} · {pf.load_case.name} · 재료 {pf.material.name} (강도 {strength:g} MPa) — 최대 폰 미세스 {r.max_von_mises:.1f} MPa "
            f"(99.5% 값 {r.percentile_von_mises(99.5):.1f}), 안전계수 {pf.safety_factor:.2f} / 목표 {pf.required_sf:g}, "
            f"최대 변위 {r.max_displacement:.3f} mm, 사면체 {len(r.tets):,}개 · 자유도 {r.n_dofs:,} · {r.solve_seconds:.0f}초. "
            f"색 막대 끝(빨강) = 재료 강도. 검은 점(max) = 최대 응력 위치. " + " ".join(pf.notes)
        )

    def _clear_views(self):
        for v in (self.view3d, self.viewfem):
            if v.plotter is not None:
                v.plotter.clear()
        self.pip_slider.setEnabled(False)
        self.cad_info.setText("2번 버튼으로 3D 모델을 만드세요.")
        self.fem_sel.clear()
        self.fem_sel.setEnabled(False)
        self.fem_info.setText("3번 버튼으로 FEM 을 실행하세요.")

    # --- 저장 · 파일 --------------------------------------------------------
    def on_save(self):
        folder = QFileDialog.getExistingDirectory(self, "결과를 저장할 폴더 (그 안에 새 폴더를 만듭니다)")
        if not folder:
            return
        import time

        try:
            self._sync_parts()
        except ConfigError:
            return
        self.save_results(Path(folder) / time.strftime("의수설계_%Y%m%d_%H%M%S"))

    def save_results(self, out: Path, block: bool = False):
        res, bundle, cfg = self.res, self.bundle, self.cfg

        def job(say):
            from ..pipeline import save_bundle
            from ..plotting import plot_linkage_poses, plot_summary
            from ..report import write_curves_csv, write_json, write_markdown

            out.mkdir(parents=True, exist_ok=True)
            images = {"DIP 곡선 · 오차 · 전달각 · 손끝 궤적": "summary.png"}
            plot_summary(cfg, res.candidates, out / "summary.png")
            for c in res.candidates:
                plot_linkage_poses(cfg, c, out / f"linkage_design{c.rank}.png")
                images[f"{c.rank}안 링크 자세"] = f"linkage_design{c.rank}.png"
                write_curves_csv(c, out / f"curves_design{c.rank}.csv")
            write_json(res, out / "result.json")
            save_bundle(bundle, out, progress=say)
            write_markdown(res, out / "report.md", images, bundle=bundle)
            (out / "input.yaml").write_text(_yaml_dump(cfg), encoding="utf-8")
            return out

        if block:
            return job(self.say)
        self._run(job, lambda p: QMessageBox.information(self, "저장 완료", f"저장했습니다:\n{p}"), "결과 저장")

    def on_open(self):
        path, _ = QFileDialog.getOpenFileName(self, "입력 YAML 열기", "", "YAML (*.yaml *.yml)")
        if not path:
            return
        try:
            cfg = load_config(path)
        except (ConfigError, FileNotFoundError) as e:
            QMessageBox.warning(self, "입력 오류", str(e))
            return
        self.panel.load(cfg)
        self.say(f"불러옴: {path}")

    def on_save_yaml(self):
        path, _ = QFileDialog.getSaveFileName(self, "입력 YAML 저장", "a_type.yaml", "YAML (*.yaml)")
        if not path:
            return
        try:
            cfg = self.panel.config()
        except ConfigError as e:
            QMessageBox.warning(self, "입력 오류", str(e))
            return
        Path(path).write_text(_yaml_dump(cfg), encoding="utf-8")
        self.say(f"저장함: {path}")

    def on_guide(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("치수 재는 법")
        lay = QVBoxLayout(dlg)
        lab = QLabel()
        pm = QPixmap(str(asset_path("measurement_guide.png")))
        lab.setPixmap(pm.scaledToWidth(1100, Qt.SmoothTransformation) if not pm.isNull() else pm)
        sc = QScrollArea()
        sc.setWidget(lab)
        lay.addWidget(sc)
        lay.addWidget(QLabel("각 치수는 3번 재서 가운데 값을 넣으세요. 표의 항목에 마우스를 올리면 재는 법이 나옵니다."))
        dlg.resize(1150, 800)
        dlg.exec()

    def on_about(self):
        QMessageBox.about(
            self,
            "프로그램 정보",
            f"{APP_TITLE} v{__version__}\n\n운동학: 프로이덴슈타인 4절 링크 + 차분진화 최적화\n"
            "강도: 자유물체도·가상일 원리, 링크·핀 해석식\n3D: CadQuery · FEM: Gmsh + scikit-fem (2차 사면체)\n\n"
            "결과는 설계 검토용입니다. 실제 착용 전 시제품 시험과 전문가 확인이 필요합니다.",
        )

    def closeEvent(self, ev):  # noqa: N802
        if self._jobs:
            ans = QMessageBox.question(self, "계산 중", "계산이 아직 끝나지 않았습니다. 계산을 버리고 끝낼까요?")
            if ans != QMessageBox.Yes:
                ev.ignore()
                return
            # 계산(최적화·FEM)은 중간에 멈출 방법이 없어, 스레드가 남은 채 끝내면 Qt 가 비정상 종료한다 → 바로 프로세스 종료
            self.hide()
            QApplication.processEvents()
            os._exit(0)
        self.view3d.close_plotter()
        self.viewfem.close_plotter()
        super().closeEvent(ev)


def _yaml_dump(cfg: ATypeConfig) -> str:
    import yaml

    d = cfg.to_dict()
    head = "# 창 프로그램에서 저장한 입력 (단위: mm, deg)\n"
    if d.get("defaulted_finger_fields"):
        head += "# defaulted_finger_fields: 실측하지 않고 기본값을 쓴 치수. 실측했으면 값을 고치고 이 목록에서 지우세요.\n"
    else:
        d.pop("defaulted_finger_fields", None)
    return head + yaml.safe_dump(d, allow_unicode=True, sort_keys=False)


def main(argv=None) -> int:
    """창 프로그램 시작. 인수: [입력.yaml] [--no-3d]"""
    argv = list(sys.argv[1:] if argv is None else argv)
    enable_3d = "--no-3d" not in argv and os.environ.get("FPD_NO_3D") != "1"
    files = [a for a in argv if not a.startswith("-")]
    if enable_3d and QApplication.instance() is None:
        gl_check.prepare_process()  # OpenGL 형식은 첫 창보다 먼저 정해야 한다
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName(APP_TITLE)
    if enable_3d:
        gl_check.get_probe().start()  # 3D 가능 여부를 자식 프로세스에서 미리 시험 (본 창이 죽지 않게)
    cfg = None
    if files:
        try:
            cfg = load_config(files[0])
        except (ConfigError, FileNotFoundError) as e:
            QMessageBox.warning(None, "입력 오류", f"{files[0]}\n{e}")
    w = MainWindow(cfg, enable_3d=enable_3d)
    if enable_3d:
        gl_check.get_probe().finished.connect(lambda r: w.say(r.summary()))
    w.show()
    smoke = os.environ.get("FPD_SMOKE_EXIT")
    if smoke:
        _smoke_test(app, w, Path(smoke))
    return app.exec()


def _smoke_test(app, w: MainWindow, out: Path) -> None:
    """자동 빌드 시험용: 창이 뜬 뒤 3D 화면(VTK)까지 실제로 한 번 그리고, 단계마다 기록하며 창을 닫는다.
    어느 단계에서 죽는지 out 파일로 알 수 있다."""
    import time

    from PySide6.QtCore import QTimer

    shown = time.time()
    out.write_text(f"window_shown_epoch={shown:.2f}\n", encoding="utf-8")

    def mark(msg: str):
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    def _done():
        if w.view3d._want_3d:
            r = gl_check.get_probe().wait()
            mark(f"gl_probe={'ok' if r.ok else 'fail'} mode={r.mode} seconds={r.seconds:.1f} :: {r.summary()}")
            for a in r.attempts:
                mark(f"gl_attempt {a['mode']}: ok={a['ok']} code={a['code']} stage={a['stage']} {a['seconds']}s "
                     f"pixel={a['pixel']} vtk={a['vtk']} info={a['info']} reason={a['reason']}")
        w.tabs.setCurrentIndex(1)  # 3D 탭을 보이게 해서 실제로 그려지게
        app.processEvents()
        p = w.view3d.ensure()
        mark(f"view={'3D(VTK)' if p is not None else '정지 그림 (' + w.view3d.reason + ')'}")
        if p is not None:
            import pyvista as pv

            p.add_mesh(pv.Sphere(radius=5.0), color=(0.85, 0.1, 0.1))
            p.reset_camera()
            p.render()
            app.processEvents()
            img = p.interactor.grabFramebuffer()
            c = img.pixelColor(img.width() // 2, img.height() // 2)
            rgb = (c.red(), c.green(), c.blue())
            mark(f"vtk_pixel={rgb} {'ok' if gl_check.is_red(rgb) else 'BAD'}")
        app.processEvents()
        w.grab().save(str(out.with_suffix(".png")))
        mark("grab=ok")
        w.close()
        mark("close=ok")

    QTimer.singleShot(1500, _done)


if __name__ == "__main__":
    sys.exit(main())
