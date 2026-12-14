# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 설정: Windows 용 독립 실행 폴더(onedir) 또는 단일 exe(onefile).

    pyinstaller packaging/fpd.spec                 # dist/FingerProsthesisDesigner/ (exe 2개 + _internal)
    set FPD_ONEFILE=1 && pyinstaller packaging/fpd.spec   # dist/FingerProsthesisDesigner.exe 하나

onedir: 압축을 풀고 FingerProsthesisDesigner.exe 를 바로 실행 (시작 빠름).
onefile: exe 하나지만 실행할 때마다 임시 폴더에 수백 MB 를 풀어서 시작이 느리다.
"""

import os

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_delvewheel_libs_directory,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

ONEFILE = os.environ.get("FPD_ONEFILE", "").strip() == "1"  # cmd 의 "set X=1 && ..." 는 끝에 공백이 붙는다
ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
APP = "FingerProsthesisDesigner"

datas = [(os.path.join(ROOT, "src", "fpd", "assets"), os.path.join("fpd", "assets"))]
binaries = []
hiddenimports = []

def _no_tests(name: str) -> bool:
    return ".tests" not in name and ".testing" not in name


for pkg in ("fpd", "OCP", "cadquery", "skfem", "pyamg", "pyvistaqt"):
    hiddenimports += collect_submodules(pkg, filter=_no_tests)
hiddenimports += [
    "vtkmodules.vtkRenderingOpenGL2",
    "vtkmodules.vtkInteractionStyle",
    "vtkmodules.vtkRenderingFreeType",
    "vtkmodules.vtkRenderingAnnotation",
    "vtkmodules.vtkIOXML",
    "vtkmodules.util.numpy_support",
    "qtpy",
]
datas += collect_data_files("cadquery")
datas += collect_data_files("casadi", excludes=["include/**", "cmake/**", "**/*.h", "**/*.hpp"])
binaries += collect_dynamic_libs("casadi")
binaries += collect_dynamic_libs("nlopt")
for meta in ("cadquery", "cadquery-ocp", "pyvista", "pyvistaqt", "scikit-fem", "pyamg", "gmsh", "vtk", "numpy", "scipy",
             "matplotlib", "PySide6", "PySide6-Essentials", "QtPy", "casadi"):
    try:
        datas += copy_metadata(meta)
    except Exception:  # noqa: BLE001
        pass

# 빌드 때 PySide6 폴더에 넣은 최신 Mesa llvmpipe (opengl32sw.dll 대체, OpenGL 4.5) 와 그 DLL 을 같은 자리에 넣는다.
# (opengl32sw.dll 은 PyInstaller 의 Qt 훅이 가져가지만 libgallium_wgl.dll 등은 Qt 파일이 아니라 직접 넣어야 함)
try:
    import PySide6

    _qtdir = os.path.dirname(PySide6.__file__)
    for _n in ("libgallium_wgl.dll", "libglapi.dll", "MESA_LICENSE.txt"):
        _p = os.path.join(_qtdir, _n)
        if os.path.exists(_p):
            (datas if _n.endswith(".txt") else binaries).append((_p, "PySide6"))
except ImportError:
    pass

# Windows 휠의 delvewheel DLL 폴더 (예: cadquery_ocp.libs, nlopt.libs)
for pkg, libdir in (("OCP", "cadquery_ocp.libs"), ("nlopt", None), ("casadi", None), ("pyamg", None)):
    try:
        datas, binaries = collect_delvewheel_libs_directory(pkg, libdir_name=libdir, datas=datas, binaries=binaries)
    except Exception:  # noqa: BLE001  (리눅스 등 delvewheel 이 아닌 휠)
        pass

excludes = [
    "tkinter", "PyQt5", "PyQt6", "PySide2", "IPython", "jupyter", "notebook", "ipywidgets",
    "trame", "trame_client", "trame_server", "trame_vtk", "trame_vuetify", "trame_common", "trame_components",
    "pyvista.trame",  # (pyvista.jupyter 는 pyvista/__init__ 이 바로 import 하므로 빼면 안 됨)
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.QtWebChannel",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.Qt3DExtras", "PySide6.QtQuick", "PySide6.QtQml",
    "PySide6.QtMultimedia", "PySide6.QtPdf", "PySide6.QtCharts", "PySide6.QtDataVisualization",
    "pytest", "_pytest",
]

a = Analysis(
    [os.path.join(SPECPATH, "fpd_app.py")],
    pathex=[os.path.join(ROOT, "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    noarchive=False,
    optimize=0,  # assert·docstring 유지 (pyamg·scipy 일부가 docstring 을 씀)
)
pyz = PYZ(a.pure)

if ONEFILE:
    exe = EXE(
        pyz, a.scripts, a.binaries, a.datas, [],
        name=APP, console=False, upx=False, debug=False, strip=False,
        runtime_tmpdir=None,
    )
else:
    gui = EXE(pyz, a.scripts, [], exclude_binaries=True, name=APP, console=False, upx=False, debug=False, strip=False)
    cli = EXE(pyz, a.scripts, [], exclude_binaries=True, name="fpd", console=True, upx=False, debug=False, strip=False)
    coll = COLLECT(gui, cli, a.binaries, a.datas, name=APP, upx=False, strip=False)
