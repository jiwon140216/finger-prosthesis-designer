"""결과 저장: result.json (기계용), report.md (사람용, 한국어), curves_designN.csv (곡선 데이터)."""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

from . import __version__
from .config import ATypeConfig
from .kinematics.type_a import VIOLATION_LABELS
from .measurements import DIMENSIONS
from .optimize.type_a import FAMILY_LABELS, Candidate, OptimizationResult


def _f(x, nd=2) -> str:
    if x is None:
        return "-"
    x = float(x)
    if math.isnan(x):
        return "-"
    if math.isinf(x):
        return "∞ (조립 실패 포함)"
    return f"{(round(x, nd) or 0.0):.{nd}f}"  # -0.00 방지


def _json_safe(o):
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return _json_safe(o.tolist())
    return o


def candidate_summary(c: Candidate) -> dict:
    ev = c.evaluation
    g = c.design.grashof()
    return {
        "rank": c.rank,
        "family": c.family,
        "family_label": FAMILY_LABELS.get(c.family, c.family),
        "mode": c.mode,
        "feasible": c.feasible,
        "within_tolerance": ev.within_tolerance,
        "cost": c.cost,
        "design": c.design.to_dict(),
        "metrics": {
            "rms_error_deg": ev.rms_error_deg,
            "max_abs_error_deg": ev.max_abs_error_deg,
            "min_transmission_deg": ev.min_transmission_deg,
            "max_tip_error_mm": ev.max_tip_error_mm,
            "max_sensitivity_deg_per_mm": ev.max_sensitivity_deg_per_mm,
            "dip_at_pip_max_deg": float(ev.motion.dip_deg[-1]),
            "min_dip_rate": float(np.nanmin(ev.motion.dip_rate)) if np.any(ev.motion.valid) else None,
            "max_dip_rate": float(np.nanmax(ev.motion.dip_rate)) if np.any(ev.motion.valid) else None,
        },
        "grashof": {"is_grashof": g.is_grashof, "kind": g.kind, "s_plus_l": g.s_plus_l, "p_plus_q": g.p_plus_q},
        "violations": ev.violations,
        "tolerance_analysis": c.robustness,
    }


def write_json(res: OptimizationResult, path: Path) -> Path:
    data = {
        "program": "finger-prosthesis-designer",
        "version": __version__,
        "created": datetime.now().isoformat(timespec="seconds"),
        "units": {"length": "mm", "angle": "deg"},
        "config": res.config.to_dict(),
        "family_status": res.family_status,
        "warnings": res.warnings,
        "candidates": [candidate_summary(c) for c in res.candidates],
        "rejected": [candidate_summary(c) for c in res.rejected],
        "n_evaluations": res.n_evaluations,
        "elapsed_s": res.elapsed_s,
    }
    path = Path(path)
    path.write_text(json.dumps(_json_safe(data), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_curves_csv(c: Candidate, path: Path) -> Path:
    """PIP 별 DIP·오차·전달각·손끝 좌표. ANSYS/CAD 교차검증용. 엑셀에서 열리도록 UTF-8 BOM."""
    m = c.evaluation.motion
    path = Path(path)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "pip_deg",
                "dip_deg",
                "target_dip_deg",
                "error_deg",
                "transmission_deg",
                "dip_rate",
                "tip_x_mm",
                "tip_y_mm",
                "rocker_pin_x_mm",
                "rocker_pin_y_mm",
            ]
        )
        for i in range(len(m.pip_deg)):
            w.writerow(
                [
                    f"{m.pip_deg[i]:.3f}",
                    f"{m.dip_deg[i]:.4f}",
                    f"{c.evaluation.target_dip_deg[i]:.4f}",
                    f"{c.evaluation.error_deg[i]:.4f}",
                    f"{m.transmission_deg[i]:.3f}",
                    f"{m.dip_rate[i]:.5f}",
                    f"{m.tip_P[i, 0]:.4f}",
                    f"{m.tip_P[i, 1]:.4f}",
                    f"{m.rocker_pin_P[i, 0]:.4f}",
                    f"{m.rocker_pin_P[i, 1]:.4f}",
                ]
            )
    return path


def _target_text(cfg: ATypeConfig) -> str:
    t = cfg.target
    if t.mode == "ratio":
        return f"DIP = {t.ratio:.4g} × PIP (반대손 측정 없음 → 문헌 근사)"
    return f"반대손 측정표 {len(t.table)}점 선형 보간"


def strength_markdown(bundle) -> list[str]:
    """강도(해석식)·3D 모델·FEM 결과 절. bundle 은 fpd.pipeline.DesignBundle."""
    from .statics.materials import LOAD_CASES

    lines: list[str] = []
    add = lines.append
    c = bundle.candidate
    add(f"## 강도 확인 ({c.rank}안, 해석식)")
    add("")
    add("손끝 하중은 손끝 바닥면에 수직으로 손등 쪽으로 미는 집기 반력으로 가정했습니다. PIP 운동 범위 전체에서 가장 불리한 자세 값입니다.")
    add("")
    add("| 항목 | " + " | ".join(r.load_case.name for r in bundle.strength) + " |")
    add("|" + "---|" * (len(bundle.strength) + 1))

    def row(name, fn):
        add(f"| {name} | " + " | ".join(fn(r) for r in bundle.strength) + " |")

    row("커플러 힘 (양쪽 합) [N]", lambda r: f"{r.max_coupler_force_n:.1f} ({'압축' if r.max_coupler_compression else '인장'})")
    row("DIP 핀 반력 [N]", lambda r: f"{r.max_dip_pin_force_n:.1f}")
    row("PIP 힌지 반력 [N]", lambda r: f"{r.max_pip_hinge_force_n:.1f}")
    row("사용자 PIP 굴곡 토크 [N·m]", lambda r: f"{r.max_pip_torque_nmm / 1000:.2f}")
    row("최소 안전계수 (목표)", lambda r: f"**{r.min_safety_factor:.2f}** ({r.required_sf:g}) {'OK' if r.ok else '부족'}")
    row("가장 약한 곳", lambda r: f"{r.critical.part} · {r.critical.mode}")
    add("")
    for r in bundle.strength:
        add(f"### {r.load_case.name} — 재료 {r.load_case.material.name}")
        add("")
        add("| 부품 | 파손 형태 | 식 | 값 | 허용 | 안전계수 | 판정 |")
        add("|---|---|---|---|---|---|---|")
        for i in sorted(r.items, key=lambda i: i.safety_factor):
            ok = "OK" if i.safety_factor >= r.required_sf else "**부족**"
            add(f"| {i.part} | {i.mode} | {i.formula} | {i.value:.2f} {i.unit} | {i.allowable:.1f} {i.unit} | {i.safety_factor:.2f} | {ok} |")
        add("")
        for n in r.notes:
            add(f"- {n}")
        add("")
    add("- 공칭 응력 식입니다. 구멍 응력집중은 아래 FEM 으로 확인합니다. 핀 접촉 마찰·충격·피로는 포함하지 않았습니다.")
    add("- PIP 토크는 손끝 힘을 버티려고 사용자가 내야 하는 힘입니다. 링크가 DIP 를 함께 굽히므로 정상 손가락보다 큽니다.")
    add("")

    if bundle.cad is not None:
        from .cad.type_a import pin_list

        cad = bundle.cad
        add("## 3D 모델")
        add("")
        add(f"- 전체 폭(좌우 옆판·커플러 포함): **{cad.total_width_mm:.1f} mm** (PIP 관절 폭 {bundle.cfg.finger.pip_width:g} mm)")
        add("- 부피와 무게 (핀 제외): " + ", ".join(f"{k} {v / 1000:.2f} cm³" for k, v in cad.volumes_mm3.items()))
        for lc in LOAD_CASES:
            add(f"  - {lc.material.name} 로 출력하면 약 {cad.mass_g(lc.material.density_g_cm3):.1f} g")
        if cad.interference:
            add("- ⚠ 부품 겹침 (자세별):")
            for h in cad.interference:
                add(f"  - PIP {h.pip_deg:.0f}°: {h.pair[0]} ↔ {h.pair[1]} {h.volume_mm3:.1f} mm³")
        else:
            add(f"- 부품·핀 겹침 없음 (PIP {', '.join(f'{p:.0f}' for p in cad.checked_pips)}° 에서 검사)")
        add("- 파일: cad/*.stl, *.step (부품별, 자기 좌표계), cad/assembly.step (최소 굽힘 자세 조립)")
        add("- 끼워맞춤 값은 **가정**입니다. `fit_coupon.stl` 을 먼저 출력해 핀이 박히는 구멍과 도는 구멍을 고르고 parts.pin_* 값을 바꾸세요.")
        add("")
        add("| 핀 | 종류 | 지름 [mm] | 길이 [mm] | 개수 | 박는 곳 | 도는 곳 |")
        add("|---|---|---|---|---|---|---|")
        for s in pin_list(bundle.cfg, cad.model.layout):
            add(f"| {s.name} | {s.kind} | {s.diameter_mm:g} | {s.length_mm:.1f} | {s.count} | {s.press_into} | {s.turns_in} |")
        add("")

    if bundle.fem:
        add("## FEM (프로그램 안 scikit-fem, 2차 사면체)")
        add("")
        add("| 부품 | 하중 경우 | 최대 폰 미세스 [MPa] | 99.5% 값 [MPa] | 재료 강도 [MPa] | 안전계수 | 최대 변위 [mm] | 요소 수 | 판정 |")
        add("|---|---|---|---|---|---|---|---|---|")
        for pf in bundle.fem:
            r = pf.result
            ok = "OK" if pf.ok else "**부족**"
            add(
                f"| {pf.part} | {pf.load_case.name} | {r.max_von_mises:.1f} | {r.percentile_von_mises(99.5):.1f} | "
                f"{pf.material.strength_mpa:g} | {pf.safety_factor:.2f} | {r.max_displacement:.3f} | {len(r.tets):,} | {ok} |"
            )
        add("")
        for pf in bundle.fem:
            for n in pf.notes:
                add(f"- {pf.part} / {pf.load_case.key}: {n}")
        add("- 경계조건: 모든 핀 힘을 구멍 면 지압(cos 분포)으로 넣고 하중이 스스로 평형인 자유물체로 풀었습니다 (3-2-1 최소 구속, 구속 반력 ≈ 0).")
        add("- 재료는 등방성 선형 탄성, 100% 채움 가정입니다. FDM 층간 강도(XY 의 약 50%)는 반영하지 않았으므로 링크는 눕혀서 출력해야 합니다.")
        add("- 결과 파일 fem/*.vtu 는 ParaView 로 열 수 있고, ANSYS 교차검증 때 같은 하중·경계조건으로 비교하면 됩니다.")
        add("")
    return lines


def write_markdown(res: OptimizationResult, path: Path, images: dict[str, str] | None = None, bundle=None) -> Path:
    cfg = res.config
    f = cfg.finger
    tol = cfg.target.tolerance_deg
    lines: list[str] = []
    add = lines.append
    add("# A형(PIP 구동) 링크 설계 결과")
    add("")
    add(f"- 생성: {datetime.now():%Y-%m-%d %H:%M} · 프로그램 v{__version__} · 계산 {res.elapsed_s:.0f}초, 목적함수 {res.n_evaluations:,}회 평가")
    add(f"- PIP 운동 범위: {cfg.motion.pip_min_deg:g}° ~ {cfg.motion.pip_max_deg:g}°")
    add(f"- 목표 DIP: {_target_text(cfg)}, 허용오차 ±{tol:g}°")
    add("- 단위: 길이 mm, 각도 deg. 좌표는 측면에서 본 시상면, +x 손끝 방향, +y 손등 방향, 굽힘이 +.")
    add("")
    if res.warnings:
        add("## ⚠ 확인할 점")
        add("")
        for w in res.warnings:
            add(f"- {w}")
        add("")

    add("## 추천 설계안")
    add("")
    if not res.candidates:
        add("제약을 모두 만족하는 안이 없습니다. 아래 '제약을 못 맞춘 설계군' 을 보고 치수나 제약을 조정하세요.")
        add("")
    else:
        hdr = "| 항목 | " + " | ".join(f"{c.rank}안 ({c.mode})" for c in res.candidates) + " |"
        add(hdr)
        add("|" + "---|" * (len(res.candidates) + 1))

        def row(name, fn):
            add(f"| {name} | " + " | ".join(fn(c) for c in res.candidates) + " |")

        row("설계군", lambda c: FAMILY_LABELS.get(c.family, c.family))
        row("DIP 오차 RMS / 최대 [deg]", lambda c: f"{_f(c.evaluation.rms_error_deg)} / {_f(c.evaluation.max_abs_error_deg)}")
        row("최소 전달각 [deg]", lambda c: _f(c.evaluation.min_transmission_deg, 1))
        row("손끝 위치 최대 오차 [mm]", lambda c: _f(c.evaluation.max_tip_error_mm))
        row("제작오차 민감도 [deg/mm]", lambda c: _f(c.evaluation.max_sensitivity_deg_per_mm, 1))
        row(
            f"공차 σ={cfg.optimizer.tolerance_sigma_mm:g}mm 에서 ±{tol:g}° 만족 비율",
            lambda c: f"{c.robustness.get('within_tolerance_rate', float('nan')) * 100:.0f}%",
        )
        row(
            f"└ 커플러 길이 ±{cfg.optimizer.coupler_adjust_range_mm:g}mm 조절 시",
            lambda c: f"{c.robustness.get('adjusted_within_tolerance_rate', float('nan')) * 100:.0f}%",
        )
        row("크랭크 a = \\|O2A\\| [mm]", lambda c: _f(c.design.a))
        row("커플러 b = \\|AB\\| [mm]", lambda c: _f(c.design.b))
        row("로커 c = \\|O4B\\| [mm]", lambda c: _f(c.design.c))
        row("지면 d = \\|O2O4\\| [mm]", lambda c: _f(c.design.d))
        row("크랭크 핀 A (근위 링, PIP 기준) [mm]", lambda c: f"({_f(c.design.crank_pin[0])}, {_f(c.design.crank_pin[1])})")
        row("로커 핀 B (끝마디, DIP 기준) [mm]", lambda c: f"({_f(c.design.rocker_pin[0])}, {_f(c.design.rocker_pin[1])})")
        row("DIP 힌지 O4 (PIP 기준) [mm]", lambda c: f"({_f(c.design.dip_pivot[0])}, {_f(c.design.dip_pivot[1])})")
        row("PIP 최대일 때 DIP [deg]", lambda c: _f(float(c.evaluation.motion.dip_deg[-1]), 1))
        row("그라쇼프 (참고)", lambda c: c.design.grashof().kind)
        add("")
        add("- **민감도** = max 1/(c·sin μ): 핀 위치나 커플러 길이가 1 mm 틀릴 때 DIP 각이 틀어지는 정도의 1차 추정.")
        add("- **공차 비율**: 핀 3곳·커플러 길이에 정규분포 오차를 넣은 몬테카를로 결과. 핀-구멍 유격(백래시)은 포함하지 않음.")
        add("- **그라쇼프**는 참고용: 이 기구는 완전 회전이 필요 없어서, 운동 범위 내 조립 가능·전달각이 실제 판정 기준.")
        add("")

    if res.rejected:
        add("## 제약을 못 맞춘 설계군 (참고)")
        add("")
        add("| 설계군 | 최대 DIP 오차 [deg] | 걸린 제약 |")
        add("|---|---|---|")
        for c in res.rejected:
            bad = [f"{VIOLATION_LABELS[k]} {v:.2f}" for k, v in c.evaluation.violations.items() if v > 1e-6]
            add(f"| {FAMILY_LABELS.get(c.family, c.family)} | {_f(c.evaluation.max_abs_error_deg)} | {'; '.join(bad) or '-'} |")
        add("")

    if images:
        add("## 그래프")
        add("")
        for title, rel in images.items():
            add(f"### {title}")
            add("")
            add(f"![{title}]({rel})")
            add("")

    add("## 입력 치수")
    add("")
    add("★ = A형 운동학 계산에 직접 쓰는 치수. (기본값) = 입력 파일에 없어서 실측이 아닌 기본값을 쓴 항목.")
    add("")
    add("| 번호 | 항목 | 쪽 | 값 [mm] | 쓰는 곳 |")
    add("|---|---|---|---|---|")
    defaulted = set(cfg.defaulted_finger_fields)
    for d in DIMENSIONS:
        v = getattr(f, d.field)
        mark = " (기본값)" if d.field in defaulted else ""
        star = "★ " if d.a_type else ""
        add(f"| {d.code} | {star}{d.name} | {d.side} | {v:g}{mark} | {d.used_for} |")
    add("")
    if bundle is not None:
        lines.extend(strength_markdown(bundle))
    else:
        add("> 이 보고서는 운동학만 담았습니다. 강도·3D·FEM 은 `fpd a-type --cad --fem` 또는 창 프로그램에서 확인합니다.")
        add("")
    path = Path(path)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
