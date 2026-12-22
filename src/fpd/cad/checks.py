"""출력 전 형상 확인: 벽 두께, 부품 사이 최소 거리."""

from __future__ import annotations

import numpy as np

from .type_a import ATypeModel, posed_shapes, tessellate


def wall_thickness(shape, n_points: int = 1500, max_angle_deg: float = 30.0, seed: int = 0):
    """표면 점에서 안쪽 법선으로 쏜 광선이 반대 면에 닿는 거리 [mm].

    두 면이 max_angle_deg 안으로 마주 보는 곳만 '벽' 으로 센다. 모따기 끝처럼 쐐기꼴로 끝나는 모서리는
    두께가 0 으로 가는 게 당연하므로 뺀다. 반환: (두께 (M,), 표면 점 (M, 3)). 점 표본이라 아주 좁은 곳은 놓칠 수 있다.
    """
    v, t = tessellate(shape, 0.05, 0.2)
    p0, e1, e2 = v[t[:, 0]], v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]
    nrm = np.cross(e1, e2)
    area = np.linalg.norm(nrm, axis=1)
    keep = area > 1e-9
    p0, e1, e2, nrm, area = p0[keep], e1[keep], e2[keep], nrm[keep], area[keep]
    nrm = nrm / area[:, None]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(area), n_points, p=area / area.sum())
    a, b = rng.random((2, n_points))
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    pts = p0[idx] + a[:, None] * e1[idx] + b[:, None] * e2[idx]
    dist = np.full(n_points, np.inf)
    for i in range(n_points):  # 묄러–트럼보어 광선-삼각형 교차
        d = -nrm[idx[i]]
        h = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, h)
        s = pts[i] - p0
        with np.errstate(divide="ignore", invalid="ignore"):  # 광선과 나란한 삼각형은 nan → 아래에서 제외
            u = np.einsum("ij,ij->i", s, h) / det
            q = np.cross(s, e1)
            w = q @ d / det
            r = np.einsum("ij,ij->i", e2, q) / det
            hit = (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9) & (r > 1e-4)
        r[~hit] = np.inf
        j = int(np.argmin(r))
        if np.isfinite(r[j]) and nrm[j] @ d > np.cos(np.radians(max_angle_deg)):
            dist[i] = r[j]
    ok = np.isfinite(dist)
    return dist[ok], pts[ok]


def min_gap(model: ATypeModel, pip_deg: float, a: str, b: str) -> float:
    """한 자세에서 두 부품 사이 최소 거리 [mm] (겹치면 0)."""
    s = posed_shapes(model, pip_deg)
    return float(s[a].distance(s[b]))
