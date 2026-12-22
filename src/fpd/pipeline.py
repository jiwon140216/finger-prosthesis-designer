"""설계 → 강도(해석식) → 3D 모델 → FEM → 저장. 명령줄·창 프로그램·자체 시험이 같이 쓴다.

무거운 모듈(cadquery, gmsh, skfem, pyvista)은 해당 단계 함수 안에서만 import 한다.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import ATypeConfig
from .optimize.type_a import Candidate, OptimizationResult, optimize_a_type
from .statics.materials import LOAD_CASES, LoadCase
from .statics.type_a import StrengthReport, all_load_cases

QUICK_OPTIMIZER = dict(maxiter=60, popsize=10, tolerance_samples=60)


def quick_config(cfg: ATypeConfig) -> ATypeConfig:
    return dataclasses.replace(cfg, optimizer=dataclasses.replace(cfg.optimizer, **QUICK_OPTIMIZER)).validate()


@dataclass
class CadSummary:
    model: object  # fpd.cad.type_a.ATypeModel
    volumes_mm3: dict[str, float]
    total_width_mm: float
    interference: list  # [Interference]
    checked_pips: list[float]

    def mass_g(self, density_g_cm3: float) -> float:
        return sum(self.volumes_mm3.values()) * density_g_cm3 / 1000.0


@dataclass
class DesignBundle:
    """한 설계안에 대한 모든 결과."""

    cfg: ATypeConfig
    candidate: Candidate
    strength: list[StrengthReport]
    cad: CadSummary | None = None
    fem: list = field(default_factory=list)  # [PartFEM]


def run_design(cfg: ATypeConfig, progress=None) -> OptimizationResult:
    return optimize_a_type(cfg, progress=progress)


def run_strength(cfg: ATypeConfig, cand: Candidate) -> list[StrengthReport]:
    return all_load_cases(cand.design, cfg)


def run_cad(cfg: ATypeConfig, cand: Candidate, progress=None, check_interference: bool = True) -> CadSummary:
    import numpy as np

    from .cad.type_a import build_model, interference_check

    say = progress or (lambda m: None)
    say("3D 모델 만드는 중 (CadQuery)...")
    model = build_model(cand.design, cfg)
    pips = list(np.linspace(cfg.motion.pip_min_deg, cfg.motion.pip_max_deg, 6))
    hits = []
    if check_interference:
        say("부품·핀 간섭 검사 중 (자세 6개)...")
        hits = interference_check(model, pips, include_pins=True)
    return CadSummary(model, model.volumes_mm3(), model.layout.total_width, hits, [float(p) for p in pips])


def run_fem(
    cfg: ATypeConfig,
    cand: Candidate,
    parts: tuple[str, ...] = ("커플러", "끝마디"),
    load_cases: tuple[LoadCase, ...] = LOAD_CASES,
    progress=None,
) -> list:
    from .fem.parts import coupler_fem, distal_fem, mesh_coupler, mesh_distal

    say = progress or (lambda m: None)
    out = []
    for part in parts:
        say(f"{part}: 메쉬 만드는 중 (Gmsh)...")
        mesh = mesh_coupler(cand.design, cfg) if part == "커플러" else mesh_distal(cand.design, cfg)
        fn = coupler_fem if part == "커플러" else distal_fem
        for lc in load_cases:
            say(f"{part}: {lc.name} 해석 중 (절점 {mesh.n_nodes:,}개, 사면체 {mesh.n_tets:,}개)...")
            out.append(fn(cand.design, cfg, lc, mesh))
    return out


def fem_to_vtu(pf, path: Path) -> Path:
    """FEM 결과를 ParaView 용 .vtu 로 저장 (렌더링 없이, ANSYS 교차검증 비교용)."""
    import numpy as np
    import pyvista as pv

    r = pf.result
    cells = np.hstack([np.full((len(r.tets), 1), 4), r.tets]).ravel()
    grid = pv.UnstructuredGrid(cells, np.full(len(r.tets), 10, dtype=np.uint8), r.points)
    grid.point_data["displacement_mm"] = r.displacement
    grid.point_data["von_mises_MPa"] = r.von_mises
    grid.point_data["max_principal_MPa"] = r.max_principal
    grid.cell_data["von_mises_elem_max_MPa"] = r.von_mises_elem_max
    grid.save(str(path))
    return path


def save_bundle(bundle: DesignBundle, out: Path, progress=None) -> dict[str, Path]:
    """3D 파일(STL·STEP), FEM(.vtu), 강도 요약(JSON)을 out 아래에 저장."""
    say = progress or (lambda m: None)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    if bundle.cad is not None:
        from .cad.type_a import export_assembly_step, export_parts

        say("STL/STEP 저장 중...")
        cad_dir = out / "cad"
        for p in export_parts(bundle.cad.model, cad_dir, "stl"):
            files[p.name] = p
        for p in export_parts(bundle.cad.model, cad_dir, "step"):
            files[p.name] = p
        files["assembly.step"] = export_assembly_step(bundle.cad.model, cad_dir / "assembly.step")
    if bundle.fem:
        fem_dir = out / "fem"
        fem_dir.mkdir(exist_ok=True)
        names = {"커플러": "coupler", "끝마디": "distal"}
        for pf in bundle.fem:
            name = f"{names.get(pf.part, 'part')}_{pf.load_case.key}.vtu"
            files[name] = fem_to_vtu(pf, fem_dir / name)
    files["strength.json"] = out / "strength.json"
    files["strength.json"].write_text(json.dumps(strength_dict(bundle), ensure_ascii=False, indent=2), encoding="utf-8")
    return files


def strength_dict(bundle: DesignBundle) -> dict:
    def item(i):
        return {
            "part": i.part, "mode": i.mode, "formula": i.formula, "value": i.value, "unit": i.unit,
            "allowable": i.allowable, "safety_factor": i.safety_factor, "pip_deg": i.pip_deg,
        }

    d = {
        "design_rank": bundle.candidate.rank,
        "statics": [
            {
                "load_case": r.load_case.key,
                "tip_force_n": r.load_case.tip_force_n,
                "material": r.load_case.material.name,
                "max_coupler_force_n": r.max_coupler_force_n,
                "coupler_in_compression": r.max_coupler_compression,
                "max_dip_pin_force_n": r.max_dip_pin_force_n,
                "max_pip_hinge_force_n": r.max_pip_hinge_force_n,
                "max_pip_torque_nm": r.max_pip_torque_nmm / 1000.0,
                "min_safety_factor": r.min_safety_factor,
                "required_safety_factor": r.required_sf,
                "items": [item(i) for i in r.items],
            }
            for r in bundle.strength
        ],
        "fem": [
            {
                "part": pf.part,
                "load_case": pf.load_case.key,
                "max_von_mises_mpa": pf.result.max_von_mises,
                "p995_von_mises_mpa": pf.result.percentile_von_mises(99.5),
                "safety_factor": pf.safety_factor,
                "max_displacement_mm": pf.result.max_displacement,
                "nodes": len(pf.result.points),
                "tets": len(pf.result.tets),
                "dofs": pf.result.n_dofs,
                "load_imbalance": pf.result.load_imbalance,
                "residual_reaction_ratio": pf.result.residual_reaction_ratio,
                "notes": pf.notes,
            }
            for pf in bundle.fem
        ],
    }
    if bundle.cad is not None:
        d["cad"] = {
            "total_width_mm": bundle.cad.total_width_mm,
            "volumes_mm3": bundle.cad.volumes_mm3,
            "interference": [{"pip_deg": h.pip_deg, "pair": list(h.pair), "volume_mm3": h.volume_mm3} for h in bundle.cad.interference],
        }
    return d
