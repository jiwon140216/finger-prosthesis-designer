"""목표 DIP 굽힘 곡선 θ_DIP,target(θ_PIP). 입출력 deg."""

from __future__ import annotations

import numpy as np

from .config import TargetSpec


def target_dip_deg(spec: TargetSpec, pip_deg) -> np.ndarray:
    pip = np.asarray(pip_deg, dtype=float)
    if spec.mode == "ratio":
        return spec.ratio * pip
    table = np.asarray(spec.table, dtype=float)
    # 범위 검사는 TargetSpec.validate 가 한다 (외삽 금지).
    return np.interp(pip, table[:, 0], table[:, 1])
