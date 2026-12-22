"""기준값(골든) 저장·비교: 같은 치수·하중으로 코드 변경 전후 결과가 바뀌었는지 숫자로 확인한다.

    fpd baseline configs/example_a_type.yaml --save 기준.json [--fem]   # 바꾸기 전: 기준 만들기
    fpd baseline --ref 기준.json [--report 비교.md]                     # 바꾼 뒤: 지금 코드로 다시 계산해 비교

기본은 기준 파일에 저장된 입력과 링크 치수(설계안)를 그대로 써서 운동학·정역학·강도식(+ FEM)만 다시 계산한다.
최적화(차분진화)를 다시 돌리지 않으므로 '계산 코드가 바뀌었는지'만 보인다. --redesign 이면 최적화부터 다시 돌려
설계안 자체가 바뀌는지도 본다 (최적화 코드를 고쳤을 때).

허용 차이 |지금 − 기준| ≤ atol + rtol·|기준|:
  운동학·정역학·강도식  rtol 1e-4  (같은 입력이면 같아야 함. OS·numpy 의 반올림 차이만 허용)
  FEM                   rtol 2 %   (Gmsh 메쉬가 OS·버전에 따라 조금 달라질 수 있음)
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ATypeConfig, config_from_dict
from .kinematics.type_a import ATypeDesign, evaluate, simulate
from .statics.materials import LOAD_CASES
from .statics.type_a import all_load_cases

FORMAT = 1
TOL_CALC = (1e-9, 1e-4)  # (atol, rtol)
TOL_FEM = (1e-9, 0.02)
FEM_MESH_COARSE = (3.0, 0.6)  # (기본 요소, 구멍 주변) [mm]: 자체 시험과 같은 거친 메쉬. 수십 초
FEM_PREFIX = "FEM "


# ---------------------------------------------------------------------------
# 값 모으기
# ---------------------------------------------------------------------------
def design_to_dict(d: ATypeDesign) -> dict:
    return {
        "crank_pin": [float(v) for v in d.crank_pin],
        "rocker_pin": [float(v) for v in d.rocker_pin],
        "dip_pivot": [float(v) for v in d.dip_pivot],
        "coupler_length": float(d.coupler_length),
        "branch": int(d.branch),
    }


def design_from_dict(x: dict) -> ATypeDesign:
    return ATypeDesign(
        crank_pin=(float(x["crank_pin"][0]), float(x["crank_pin"][1])),
        rocker_pin=(float(x["rocker_pin"][0]), float(x["rocker_pin"][1])),
        dip_pivot=(float(x["dip_pivot"][0]), float(x["dip_pivot"][1])),
        coupler_length=float(x["coupler_length"]),
        branch=int(x["branch"]),
    )


def load_inputs() -> dict:
    """코드 안에 정해 둔 하중·재료 (YAML 이 아니라 코드에 있으므로 따로 기록해 바뀌면 알린다)."""
    out = {}
    for lc in LOAD_CASES:
        m = lc.material
        out[lc.key] = {
            "tip_force_n": lc.tip_force_n, "material": m.key, "youngs_modulus_mpa": m.youngs_modulus_mpa,
            "poisson": m.poisson, "strength_mpa": m.strength_mpa,
        }
    return out


def _tag(lc) -> str:
    return f"{lc.name.split(' (')[0]} {lc.tip_force_n:g}N"


def _num(v) -> float | str:
    v = float(v)
    if math.isfinite(v):
        return v
    return "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")


def measure(
    cfg: ATypeConfig, design: ATypeDesign, fem: bool = False, fem_mesh=FEM_MESH_COARSE, progress=None
) -> dict[str, float | str]:
    """설계안 하나의 핵심 숫자들 (이름 → 값). 이름에 단위를 붙인다."""
    say = progress or (lambda m: None)
    v: dict[str, float | str] = {}

    def put(key: str, value):
        k, n = key, 2
        while k in v:  # 같은 이름이 또 나오면 번호를 붙인다
            k, n = f"{key} #{n}", n + 1
        v[k] = _num(value)

    put("설계/크랭크 a=|O2A| [mm]", design.a)
    put("설계/커플러 b [mm]", design.b)
    put("설계/로커 c=|O4B| [mm]", design.c)
    put("설계/바닥 d=|O2O4| [mm]", design.d)
    for name, p in (("크랭크 핀 A", design.crank_pin), ("로커 핀 B", design.rocker_pin), ("DIP 축 O4", design.dip_pivot)):
        put(f"설계/{name} x [mm]", p[0])
        put(f"설계/{name} y [mm]", p[1])

    say("운동학 계산 중...")
    ev = evaluate(design, cfg)
    put("운동학/DIP RMS 오차 [deg]", ev.rms_error_deg)
    put("운동학/DIP 최대 오차 [deg]", ev.max_abs_error_deg)
    put("운동학/최소 전달각 [deg]", ev.min_transmission_deg)
    put("운동학/손끝 최대 위치 오차 [mm]", ev.max_tip_error_mm)
    put("운동학/제작 오차 민감도 [deg/mm]", ev.max_sensitivity_deg_per_mm)
    put("운동학/제약 위반 합", sum(ev.violations.values()))
    lo, hi = cfg.motion.pip_min_deg, cfg.motion.pip_max_deg
    pips = [lo] + [p for p in (30.0, 60.0, 90.0) if lo < p < hi] + [hi]
    m = simulate(design, cfg.finger, np.array(pips, dtype=float))
    for p, d in zip(pips, m.dip_deg):
        put(f"운동학/DIP 각 @PIP {p:g}° [deg]", d)

    say("정역학·강도식 계산 중...")
    for rep in all_load_cases(design, cfg):
        t = _tag(rep.load_case)
        put(f"{t}/커플러 최대 힘 [N]", rep.max_coupler_force_n)
        put(f"{t}/DIP 핀 최대 힘 [N]", rep.max_dip_pin_force_n)
        put(f"{t}/PIP 힌지 최대 힘 [N]", rep.max_pip_hinge_force_n)
        put(f"{t}/PIP 최대 토크 [N·mm]", rep.max_pip_torque_nmm)
        put(f"{t}/가장 불리한 PIP [deg]", rep.worst_pip_deg)
        put(f"{t}/최소 안전계수 (해석식)", rep.min_safety_factor)
        for it in rep.items:
            put(f"{t}/안전계수 {it.part} · {it.mode}", it.safety_factor)

    if fem:
        from .fem.parts import FEM_PARTS, SHELL_PARTS

        h, h_hole = fem_mesh
        cfg_m = dataclasses.replace(
            cfg, analysis=dataclasses.replace(cfg.analysis, fem_mesh_size_mm=float(h), fem_hole_mesh_size_mm=float(h_hole))
        )
        for part, (mesh_fn, fem_fn, _) in FEM_PARTS.items():
            say(f"FEM {part}: 메쉬 만드는 중...")
            mesh = mesh_fn(design, cfg_m)
            pose = {"pip_deg": cfg.motion.pip_min_deg} if part in SHELL_PARTS else {}
            name = f"{part} @PIP {pose['pip_deg']:g}°" if pose else part
            for lc in LOAD_CASES:
                say(f"FEM {part}: {lc.name} 해석 중...")
                pf = fem_fn(design, cfg_m, lc, mesh, **pose)
                r = pf.result
                t = f"{FEM_PREFIX}{_tag(lc)}"
                put(f"{t}/{name} 최대 von Mises [MPa]", r.max_von_mises)
                put(f"{t}/{name} 99.5% von Mises [MPa]", r.percentile_von_mises(99.5))
                put(f"{t}/{name} 안전계수", pf.safety_factor)
                put(f"{t}/{name} 최대 변위 [mm]", r.max_displacement)
                put(f"{t}/{name} 자유도 수", r.n_dofs)
    return v


# ---------------------------------------------------------------------------
# 저장·불러오기
# ---------------------------------------------------------------------------
def _git_commit() -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5,
            cwd=Path(__file__).resolve().parent,
        )
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _versions() -> dict[str, str]:
    import platform
    import sys

    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "scipy", "gmsh", "skfem"):
        try:
            out[mod] = str(getattr(__import__(mod), "__version__", "?"))
        except Exception:  # noqa: BLE001
            out[mod] = "-"
    return out


def make_baseline(
    cfg: ATypeConfig, design: ATypeDesign, values: dict, fem: bool, fem_mesh=FEM_MESH_COARSE, source: str = "",
    optimizer: str = "",
) -> dict:
    return {
        "format": FORMAT,
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "source_config": source,
        "optimizer": optimizer,
        "versions": _versions(),
        "settings": {"fem": bool(fem), "fem_mesh_mm": [float(fem_mesh[0]), float(fem_mesh[1])]},
        "config": cfg.to_dict(),
        "loads": load_inputs(),
        "design": design_to_dict(design),
        "values": values,
    }


def save_baseline(path: Path, data: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def load_baseline(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(f"{path}: 기준 파일 형식이 다릅니다 (format={data.get('format')}, 지금 {FORMAT})")
    return data


def baseline_config(data: dict) -> ATypeConfig:
    return config_from_dict(data["config"])


# ---------------------------------------------------------------------------
# 비교
# ---------------------------------------------------------------------------
@dataclass
class Row:
    key: str
    old: float | str | None
    new: float | str | None
    status: str  # 같음 / 변화 / 새 항목 / 없어짐

    @property
    def diff(self) -> float | None:
        if isinstance(self.old, float) and isinstance(self.new, float):
            return self.new - self.old
        return None

    @property
    def rel_pct(self) -> float | None:
        d = self.diff
        if d is None or self.old == 0:
            return None
        return 100.0 * d / abs(self.old)


def tolerance(key: str) -> tuple[float, float]:
    return TOL_FEM if key.startswith(FEM_PREFIX) else TOL_CALC


def _close(old, new, atol: float, rtol: float) -> bool:
    if isinstance(old, str) or isinstance(new, str):
        return old == new
    return abs(new - old) <= atol + rtol * abs(old)


def compare(old: dict, new: dict) -> list[Row]:
    rows = []
    for k, o in old.items():
        if k not in new:
            rows.append(Row(k, o, None, "없어짐"))
            continue
        n = new[k]
        o = float(o) if isinstance(o, int) else o
        n = float(n) if isinstance(n, int) else n
        rows.append(Row(k, o, n, "같음" if _close(o, n, *tolerance(k)) else "변화"))
    rows += [Row(k, None, n, "새 항목") for k, n in new.items() if k not in old]
    return rows


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def input_differences(ref: dict, cfg: ATypeConfig, include_optimizer: bool = False) -> list[str]:
    """기준 파일의 입력(치수·설정·코드 안 하중·재료)과 지금 입력이 다른 곳."""
    a = _flatten({"config": ref["config"], "loads": ref.get("loads", {})})
    b = _flatten({"config": cfg.to_dict(), "loads": load_inputs()})
    out = []
    for k in sorted(set(a) | set(b)):
        if not include_optimizer and k.startswith("config.optimizer."):
            continue
        if a.get(k) != b.get(k):
            out.append(f"{k}: {a.get(k, '없음')} → {b.get(k, '없음')}")
    return out


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, str):
        return v
    return f"{v:.6g}"


def format_rows(rows: list[Row], show_all: bool = False) -> list[str]:
    lines = []
    for r in rows:
        if r.status == "같음" and not show_all:
            continue
        rel = r.rel_pct
        extra = f" ({rel:+.3g}%)" if rel is not None and r.status != "같음" else ""
        lines.append(f"  [{r.status}] {r.key}: {_fmt(r.old)} → {_fmt(r.new)}{extra}")
    return lines


def markdown_report(rows: list[Row], ref: dict, ref_path: str, notes: list[str]) -> str:
    n_changed = sum(r.status != "같음" for r in rows)
    out = [
        "# 기준값 비교",
        "",
        f"- 기준 파일: `{ref_path}` (만든 때 {ref.get('created', '?')}, 커밋 {ref.get('git_commit') or '?'})",
        f"- 지금 커밋: {_git_commit() or '?'}",
        f"- 결과: 항목 {len(rows)}개 중 **{n_changed}개 바뀜**",
        "",
    ]
    for n in notes:
        out.append(f"> {n}")
    if notes:
        out.append("")
    out += ["| 판정 | 항목 | 기준 | 지금 | 차이 | 차이 % |", "|---|---|---:|---:|---:|---:|"]
    order = {"변화": 0, "새 항목": 1, "없어짐": 2, "같음": 3}
    for r in sorted(rows, key=lambda r: order[r.status]):
        rel = r.rel_pct
        d = r.diff
        out.append(
            f"| {r.status} | {r.key.replace('|', chr(92) + '|')} | {_fmt(r.old)} | {_fmt(r.new)} | "
            f"{'' if d is None else f'{d:+.4g}'} | "
            f"{'' if rel is None else f'{rel:+.3g}'} |"
        )
    return "\n".join(out) + "\n"
