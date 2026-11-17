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


def write_markdown(res: OptimizationResult, path: Path, images: dict[str, str] | None = None) -> Path:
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

    add("## 입력 치수 (12곳, 임시 정의)")
    add("")
    add("| 번호 | 항목 | 값 [mm] |")
    add("|---|---|---|")
    labels = [
        ("D1", "근위지골 길이 (MCP→PIP 중심)", f.proximal_length),
        ("D2", "근위지골 중간 폭", f.proximal_width),
        ("D3", "근위지골 중간 높이", f.proximal_height),
        ("D4", "PIP 관절 폭", f.pip_width),
        ("D5", "PIP 관절 높이", f.pip_height),
        ("D6", "잔존 중간마디 길이 (PIP 중심→끝)", f.stump_length),
        ("D7", "잔존부 폭", f.stump_width),
        ("D8", "잔존부 높이", f.stump_height),
        ("D9", "건측 중간마디 길이 (PIP→DIP 중심)", f.middle_length),
        ("D10", "건측 끝마디 길이 (DIP 중심→손끝)", f.distal_length),
        ("D11", "건측 DIP 관절 폭", f.dip_width),
        ("D12", "건측 DIP 관절 높이", f.dip_height),
    ]
    for code, name, v in labels:
        add(f"| {code} | {name} | {v:g} |")
    add("")
    add("> 이 결과는 운동학(각도·궤적·간섭)만 본 것입니다. 손끝 힘·링크 응력·FEM 은 다음 단계에서 확인합니다.")
    add("")
    path = Path(path)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
