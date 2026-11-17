"""2D 기하 유틸리티 (모두 numpy 벡터화).

단위: 길이 mm, 각도 rad (이 모듈 내부는 전부 rad).
좌표는 오른손 좌표계, 각도는 +x 축에서 반시계(CCW)가 + 이다.
"""

from __future__ import annotations

import numpy as np


def rot(theta) -> np.ndarray:
    """회전 행렬 R(θ). θ 가 배열이면 (..., 2, 2) 를 돌려준다."""
    theta = np.asarray(theta, dtype=float)
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([c, -s], axis=-1), np.stack([s, c], axis=-1)], axis=-2)


def rotate(points, theta) -> np.ndarray:
    """점(벡터)을 원점 기준으로 θ 만큼 CCW 회전.

    points: (..., 2), theta: 스칼라 또는 points 앞쪽 차원과 브로드캐스트 가능한 배열.
    """
    p = np.asarray(points, dtype=float)
    theta = np.asarray(theta, dtype=float)
    c, s = np.cos(theta), np.sin(theta)
    x, y = p[..., 0], p[..., 1]
    return np.stack([c * x - s * y, s * x + c * y], axis=-1)


def wrap_to_pi(angle):
    """각도를 (-π, π] 로 감는다."""
    a = np.asarray(angle, dtype=float)
    w = np.mod(a + np.pi, 2.0 * np.pi) - np.pi
    # mod 결과 -π 는 +π 로 (구간을 (-π, π] 로 맞춤)
    return np.where(w <= -np.pi, w + 2.0 * np.pi, w)


def angle_of(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return np.arctan2(v[..., 1], v[..., 0])


def norm(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return np.hypot(v[..., 0], v[..., 1])


def point_segment_distance(p, a, b) -> np.ndarray:
    """점 p 와 선분 ab 사이의 최단거리 (브로드캐스트)."""
    p, a, b = (np.asarray(x, dtype=float) for x in (p, a, b))
    ab = b - a
    ap = p - a
    denom = np.sum(ab * ab, axis=-1)
    t = np.where(denom > 0, np.sum(ap * ab, axis=-1) / np.where(denom > 0, denom, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    closest = a + t[..., None] * ab
    return norm(p - closest)


def segment_segment_distance(p1, q1, p2, q2) -> np.ndarray:
    """선분 p1q1 과 선분 p2q2 사이의 최단거리 (2D, 브로드캐스트).

    2D 에서는 두 선분이 교차하면 0, 아니면 네 끝점-선분 거리 중 최솟값이다.
    """
    p1, q1, p2, q2 = (np.asarray(x, dtype=float) for x in (p1, q1, p2, q2))
    d = np.minimum.reduce(
        [
            point_segment_distance(p1, p2, q2),
            point_segment_distance(q1, p2, q2),
            point_segment_distance(p2, p1, q1),
            point_segment_distance(q2, p1, q1),
        ]
    )
    return np.where(segments_intersect(p1, q1, p2, q2), 0.0, d)


def _cross(o, a, b):
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (
        b[..., 0] - o[..., 0]
    )


def segments_intersect(p1, q1, p2, q2) -> np.ndarray:
    """두 선분이 (끝점이 아닌 곳에서) 엄격히 교차하는지. 접촉·평행 겹침은 거리 계산이 처리."""
    d1 = _cross(p2, q2, p1)
    d2 = _cross(p2, q2, q1)
    d3 = _cross(p1, q1, p2)
    d4 = _cross(p1, q1, q2)
    return (d1 * d2 < 0) & (d3 * d4 < 0)
