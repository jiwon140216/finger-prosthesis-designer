"""자체 시험: 설치본·실행파일(exe)에서 모든 단계가 실제로 도는지 작게 한 번 돌려 본다.

    fpd selftest --out 폴더 [--render]
    FingerProsthesisDesigner.exe --selftest 폴더

결과: 폴더/selftest.log (사람용), 폴더/selftest.json (단계별 성공·시간). 모두 성공하면 종료 코드 0.
"""

from __future__ import annotations

import json
import platform
import sys
import time
import traceback
from pathlib import Path


def _versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0], "platform": platform.platform(), "frozen": str(getattr(sys, "frozen", False))}
    for mod in ("numpy", "scipy", "matplotlib", "yaml", "cadquery", "gmsh", "skfem", "pyamg", "vtk", "pyvista", "PySide6"):
        try:
            m = __import__(mod)
            out[mod] = str(getattr(m, "__version__", "ok"))
        except Exception as e:  # noqa: BLE001
            out[mod] = f"없음 ({e.__class__.__name__}: {e})"
    return out


def run_selftest(out: Path, render: bool = False) -> int:
    import numpy as np

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "selftest.log"
    steps: list[dict] = []
    log = open(log_path, "w", encoding="utf-8")

    def say(msg: str):
        log.write(msg + "\n")
        log.flush()
        try:
            print(msg, flush=True)
        except Exception:  # noqa: BLE001  (창 모드 exe 는 stdout 이 없을 수 있음)
            pass

    state: dict = {}

    def step(name: str, fn):
        t0 = time.perf_counter()
        say(f"[시작] {name}")
        try:
            detail = fn()
            ok = True
        except Exception as e:  # noqa: BLE001
            detail = f"{e.__class__.__name__}: {e}"
            say(traceback.format_exc())
            ok = False
        dt = time.perf_counter() - t0
        steps.append({"step": name, "ok": ok, "seconds": round(dt, 2), "detail": detail})
        say(f"[{'성공' if ok else '실패'}] {name} ({dt:.1f}s) {detail or ''}")
        return ok

    say("== 손가락 의수 설계 프로그램 자체 시험 ==")
    for k, v in _versions().items():
        say(f"  {k}: {v}")

    def s_design():
        import dataclasses

        from .config import default_config
        from .pipeline import run_design

        cfg = default_config()
        cfg = dataclasses.replace(
            cfg, optimizer=dataclasses.replace(cfg.optimizer, maxiter=25, popsize=8, tolerance_samples=30, alt_robustness_weights=())
        ).validate()
        res = run_design(cfg)
        if not res.candidates:
            raise RuntimeError("설계안이 나오지 않았습니다")
        state["cfg"], state["cand"] = cfg, res.candidates[0]
        ev = res.candidates[0].evaluation
        return f"설계안 {len(res.candidates)}개, 1안 DIP 최대 오차 {ev.max_abs_error_deg:.2f}°"

    def s_strength():
        from .pipeline import run_strength
        from .statics.type_a import link_forces, virtual_work_pip_torque

        cfg, cand = state["cfg"], state["cand"]
        state["strength"] = run_strength(cfg, cand)
        pip = np.linspace(cfg.motion.pip_min_deg, cfg.motion.pip_max_deg, 11)
        a = link_forces(cand.design, cfg, pip, 20.0).pip_torque_nmm
        b = virtual_work_pip_torque(cand.design, cfg, pip, 20.0)
        err = float(np.max(np.abs(a - b)) / np.max(np.abs(b)))
        if err > 1e-5:
            raise RuntimeError(f"가상일 검산 불일치 {err:.2e}")
        return "; ".join(f"{r.load_case.key} 최소 안전계수 {r.min_safety_factor:.2f}" for r in state["strength"]) + f" (가상일 검산 오차 {err:.1e})"

    def s_cad():
        from .cad.type_a import build_model, export_assembly_step, export_parts, interference_check

        cfg, cand = state["cfg"], state["cand"]
        model = build_model(cand.design, cfg)
        if not all(model.check_valid().values()):
            raise RuntimeError(f"유효하지 않은 솔리드: {model.check_valid()}")
        hits = interference_check(model, [cfg.motion.pip_min_deg, 0.5 * (cfg.motion.pip_min_deg + cfg.motion.pip_max_deg)])
        files = export_parts(model, out / "cad", "stl")
        export_assembly_step(model, out / "cad" / "assembly.step")
        state["model"] = model
        return f"부품 {len(model.parts)}개, STL {len(files)}개, 겹침 {len(hits)}건, 폭 {model.layout.total_width:.1f} mm"

    def s_fem():
        import dataclasses

        from .fem.parts import FEM_PARTS
        from .pipeline import fem_to_vtu
        from .statics.materials import LOAD_CASES

        cfg, cand = state["cfg"], state["cand"]
        coarse = dataclasses.replace(cfg, analysis=dataclasses.replace(cfg.analysis, fem_mesh_size_mm=3.0, fem_hole_mesh_size_mm=0.6))
        msgs = []
        for part, (_, fn, fname) in FEM_PARTS.items():
            pose = {"pip_deg": cfg.motion.pip_min_deg} if part in ("근위 링", "중간 소켓") else {}  # 시간 절약: 자세 하나만
            pf = fn(cand.design, coarse, LOAD_CASES[0], **pose)
            r = pf.result
            if not np.isfinite(r.max_von_mises) or r.residual_reaction_ratio > 1e-6 or r.load_imbalance > 0.02:
                raise RuntimeError(f"{pf.part}: 결과 이상 (최대 {r.max_von_mises}, 잔여 반력 {r.residual_reaction_ratio:.1e})")
            fem_to_vtu(pf, out / f"fem_{fname}.vtu")
            msgs.append(f"{pf.part} 최대 {r.max_von_mises:.1f} MPa (자유도 {r.n_dofs:,}, {r.solve_seconds:.1f}s)")
        return "; ".join(msgs)

    def s_render():
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        import pyvista as pv

        from .cad.type_a import PART_COLORS, posed_shapes, tessellate

        pl = pv.Plotter(off_screen=True, window_size=(800, 600))
        for k, shp in posed_shapes(state["model"], 30.0).items():
            v, t = tessellate(shp, 0.2, 0.4)
            faces = np.hstack([np.full((len(t), 1), 3), t]).ravel()
            key = next((c for c in PART_COLORS if k.startswith(c)), "핀")
            pl.add_mesh(pv.PolyData(v, faces), color=PART_COLORS[key])
        pl.screenshot(str(out / "render.png"))
        pl.close()
        from PySide6.QtWidgets import QApplication

        from .gui.app import MainWindow

        app = QApplication.instance() or QApplication([])
        w = MainWindow(enable_3d=False)
        w.show()
        app.processEvents()
        w.grab().save(str(out / "window.png"))
        w.close()
        return "3D 렌더 + 창 생성 성공"

    ok = step("1. 링크 설계 (차분진화, 축소 설정)", s_design)
    ok = ok and step("2. 정역학·강도 (가상일 검산 포함)", s_strength)
    ok = ok and step("3. 3D 모델·간섭·STL/STEP", s_cad)
    ok = ok and step("4. FEM (부품 4개, 거친 메쉬)", s_fem)
    if ok and render:
        ok = step("5. 3D 화면·창 프로그램", s_render)
    total = all(s["ok"] for s in steps)
    (out / "selftest.json").write_text(
        json.dumps({"ok": total, "versions": _versions(), "steps": steps}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    say(f"== 결과: {'모두 성공' if total else '실패 있음'} ==")
    log.close()
    return 0 if total else 1
