"""A형 의수의 파라메트릭 3D 모델 (CadQuery).

목적: 크기·간섭 확인, 시험 출력용 STL/STEP, 프로그램 안 FEM 형상. 끼워맞춤 값은 가정이라 시편(fit_coupon)으로 먼저 맞춘다.

좌표 (운동학과 같음, 길이 mm): x = 손끝 방향, y = 손등, z = 손가락 옆(측면). 부품은 각자 자기 프레임에서 만든다.
    근위 링 + 옆판 ........ P 프레임 (원점 PIP 중심)
    중간 소켓 + 옆판 ...... M 프레임 (원점 PIP 중심, O4 = DIP 힌지)
    끝마디 + 귀(lug) ...... D 프레임 (원점 DIP 힌지)
    커플러 ................ 자기 프레임 (A = 원점, B = (b, 0))

측면 층 구조 (z ≥ 0 쪽, 반대쪽은 대칭)
    z1 ~ z1+tp           1층: 중간 소켓 옆판 (PIP 힌지 O2, DIP 힌지 O4)
    z1+tp+g ~ z1+2tp+g   2층: 근위 링 옆판 (O2, A) / 끝마디 귀 (O4, B)
    그 바깥 + g ~ + tl   3층: 커플러 (A–B)
O2·O4 핀은 2층 바깥면에서 끝나서 3층(커플러)과 부딪히지 않는다.

핀 고정 = 압입 (E링은 O2·O4 핀 끝을 커플러 층으로 내밀어야 해서 폭이 더 늘고 핀에 홈 가공이 필요)
    O2 (양쪽 1개씩)  소켓 옆판에 박고 링 옆판에서 돈다. 구멍의 손가락 쪽은 바닥(pin_floor)으로 막는다.
    O4 (긴 핀 1개)   소켓 옆판 두 장에 박고 코 안쪽은 헐겁게, 끝마디 귀에서 돈다.
    A, B (머리 핀)   링 옆판 / 끝마디 귀에 박고 커플러에서 돈다. 머리가 커플러 빠짐을 막는다.

관절 간섭을 피하는 방법
    DIP: 중간부 코는 O4 중심 반지름 R_n 원통으로 끝나고, 끝마디는 반지름 R_n+g 오목면으로 시작한다.
         손바닥 쪽은 두 부품을 각각 β = (최대 DIP + 여유)/2 로 비스듬히 깎아(마이터) 최대 굽힘에서 맞닿게 한다.
    PIP: 소켓 손바닥 쪽 테두리를 열고, 근위 링 앞쪽은 최대 굽힘 때의 소켓 윤곽 + 틈만큼 비스듬히 깎는다 (_ring_relief).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import ConvexHull

from ..config import ATypeConfig
from ..kinematics.type_a import ATypeDesign, simulate
from .layout import Layout, layout


def _cq():
    import cadquery as cq

    return cq


# ---------------------------------------------------------------------------
# CadQuery 도우미
# ---------------------------------------------------------------------------
def _hull_points(circles: list[tuple[tuple[float, float], float]], rects=(), n: int = 40) -> list[tuple[float, float]]:
    pts = []
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    for (cx, cy), r in circles:
        pts.extend(zip(cx + r * np.cos(t), cy + r * np.sin(t)))
    for x0, x1, y0, y1 in rects:
        pts.extend([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    pts = np.asarray(pts)
    h = ConvexHull(pts)
    return [tuple(map(float, pts[i])) for i in h.vertices]


def _plate(poly, z0: float, z1: float):
    """xy 다각형을 z0~z1 로 돌출."""
    cq = _cq()
    return cq.Workplane("XY", origin=(0, 0, z0)).polyline(poly).close().extrude(z1 - z0).val()


def _both_sides(poly, z0: float, z1: float):
    return _plate(poly, z0, z1).fuse(_plate(poly, -z1, -z0))


def _zcyl(center, r: float, z0: float, z1: float):
    cq = _cq()
    return cq.Workplane("XY", origin=(center[0], center[1], z0)).circle(r).extrude(z1 - z0).val()


def _ellipse_wire(x: float, a: float, b: float):
    """x 위치의 타원 단면 (y 반지름 a, z 반지름 b)."""
    cq = _cq()
    return cq.Workplane("YZ", origin=(x, 0, 0)).ellipse(max(a, 0.05), max(b, 0.05)).val()


def _loft(sections):
    cq = _cq()
    wires = [_ellipse_wire(*s) for s in sections]
    return cq.Solid.makeLoft(wires, False)


def _box(x0, x1, y0, y1, z0, z1):
    cq = _cq()
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0)).val()


def _palmar_wedge(origin, beta_deg: float, part: str, R: float = 200.0, zh: float = 100.0):
    """관절 손바닥 쪽 마이터 쐐기 (빼낼 영역).

    part="behind": 관절 뒤 부품용. 원점에서 수직 아래(−y)로부터 −x 쪽으로 β 기울어진 선의 앞쪽 손바닥 영역.
    part="ahead":  관절 앞 부품용. 수직 아래로부터 +x 쪽으로 β 기울어진 선의 뒤쪽 손바닥 영역.
    앞 부품이 φ 만큼 굽으면 선이 φ 돌아가므로 φ = 2β 에서 두 면이 맞닿는다.
    """
    ox, oy = origin
    b = np.radians(beta_deg)
    if part == "behind":
        poly = [(ox, oy), (ox - R * np.sin(b), oy - R * np.cos(b)), (ox + R, oy - R), (ox + R, oy)]
    elif part == "ahead":
        poly = [(ox, oy), (ox + R * np.sin(b), oy - R * np.cos(b)), (ox - R, oy - R), (ox - R, oy)]
    else:
        raise ValueError(part)
    return _plate([tuple(map(float, q)) for q in poly], -zh, zh)


def _hole(center, r: float, z0: float, z1: float):
    """양쪽(±z) 에 같은 구멍을 뚫을 원기둥 두 개. |z| = z0 ~ z1."""
    return _zcyl(center, r, z0, z1).fuse(_zcyl(center, r, -z1, -z0))


def _palm_trim_x(cfg: ATypeConfig, L: Layout) -> float:
    """소켓 손바닥 쪽을 연 끝 (M 프레임 x)."""
    return L.socket_start + 0.4 * cfg.finger.stump_length


def _socket_plate_poly(design: ATypeDesign, L: Layout):
    h = L.plate_half_height
    circles = [((0.0, 0.0), L.r_boss), (tuple(map(float, design.dip_pivot)), L.r_boss)]
    return _hull_points(circles, rects=[(L.socket_start, L.socket_end, -h, h)])


def _ring_relief(design: ATypeDesign, cfg: ATypeConfig, L: Layout) -> list:
    """근위 링에서 빼낼 영역의 옆모습 다각형 (P 프레임): 최대 굽힘 자세의 소켓 몸통·옆판 윤곽을 틈만큼 키우고 +x 로 연장.

    링에 닿는 소켓 손바닥 쪽 점들은 굽힐수록 −x 로만 다가오므로 최대 굽힘 자세가 가장 불리하다.
    """
    (a0, _), (a1, _) = L.socket_outer
    s0, se, xt = L.socket_start, L.socket_end, _palm_trim_x(cfg, L)
    o4x = max(float(design.dip_pivot[0]), se)
    a_t = a0 + (a1 - a0) * (xt - s0) / (se - s0)
    body = [(xt, 0.0), (xt, -a_t), (se, -a1), (o4x, -L.nose_radius), (o4x, 0.0)]
    c = cfg.parts.ring_relief_clearance_mm
    t = np.radians(cfg.motion.pip_max_deg)
    out = []
    for poly in (body, _socket_plate_poly(design, L)):
        q = np.asarray(poly, dtype=float)
        q = np.column_stack([q[:, 0] * np.cos(t) + q[:, 1] * np.sin(t), -q[:, 0] * np.sin(t) + q[:, 1] * np.cos(t)])
        q = np.vstack([q, q + [50.0, 0.0]])
        out.append(_hull_points([(tuple(p), c) for p in q], n=24))
    return out


# ---------------------------------------------------------------------------
# 부품
# ---------------------------------------------------------------------------
def proximal_ring(design: ATypeDesign, cfg: ATypeConfig, L: Layout | None = None):
    """근위 링 + 2층 옆판 (P 프레임). 구멍: O2(PIP 힌지), A(크랭크 핀)."""
    L = L or layout(design, cfg)
    p = cfg.parts
    x0, x1 = L.ring_x
    ai, bi = L.ring_inner
    ao, bo = ai + p.shell_wall_mm, bi + p.shell_wall_mm
    ring = _loft([(x0, ao, bo), (x1, ao, bo)])
    h_att = 0.7 * ao
    poly = _hull_points([((0.0, 0.0), L.r_boss), (design.crank_pin, L.r_boss)], rects=[(x0, x1, -h_att, h_att)])
    body = ring.fuse(_both_sides(poly, L.z2, L.z2o))
    body = body.fuse(_box(x0, x1, -h_att, h_att, -L.z2o, L.z2o))  # 링 ↔ 옆판 연결 살
    body = body.cut(_loft([(x0 - 1, ai, bi), (x1 + 1, ai, bi)]))  # 손가락 자리
    # 2층 옆판 안쪽(1층 자리)은 비운다: 소켓 옆판이 PIP 힌지 둘레로 들어온다
    body = body.cut(_box(x1, 50, -50, 50, -L.z2 + 1e-3, L.z2 - 1e-3))
    for poly in _ring_relief(design, cfg, L):  # 최대 굽힘에서 소켓 손바닥 쪽이 들어오는 자리
        body = body.cut(_plate(poly, -L.z2 + 1e-3, L.z2 - 1e-3))
    for c, r in (((0.0, 0.0), L.r_run), (design.crank_pin, L.r_press)):  # 옆판만 뚫는다 (손가락 쪽은 막힘)
        body = body.cut(_hole(c, r, L.z2, L.z2o + 1))
    return body.clean()


def middle_socket(design: ATypeDesign, cfg: ATypeConfig, L: Layout | None = None):
    """중간 소켓 + 코 + 1층 옆판 (M 프레임). 구멍: O2, O4."""
    L = L or layout(design, cfg)
    f, p = cfg.finger, cfg.parts
    fit, wall = p.fit_clearance_mm, p.shell_wall_mm
    o4 = (float(design.dip_pivot[0]), float(design.dip_pivot[1]))
    s0, se = L.socket_start, L.socket_end
    cav0 = (f.stump_height / 2 + fit, f.stump_width / 2 + fit)
    cav1 = (f.stump_tip_height / 2 + fit, f.stump_tip_width / 2 + fit)
    out0 = (cav0[0] + wall, cav0[1] + wall)
    out1 = (cav1[0] + wall, cav1[1] + wall)
    zb = L.z1 - p.layer_gap_mm  # 코 반폭 (1층 옆판 안쪽)
    Rn = L.nose_radius
    body = _loft([(s0, *out0), (se, *out1)])
    if o4[0] > se:
        body = body.fuse(_loft([(se - 0.5, *out1), (o4[0], Rn, min(out1[1], zb))]))
    # 1층 옆판 + 소켓 옆면과 옆판을 잇는 살
    h_s = L.plate_half_height
    body = body.fuse(_both_sides(_socket_plate_poly(design, L), L.z1, L.z1o))
    body = body.fuse(_box(s0, se, -h_s, h_s, -L.z1o, L.z1o))
    web_x1 = o4[0] - Rn - L.joint_gap
    if web_x1 > se:
        body = body.fuse(_box(se - 0.5, web_x1, -0.6 * Rn, 0.6 * Rn, -L.z1o, L.z1o))
    body = body.cut(_loft([(-1.0, *cav0), (0.0, *cav0), (f.stump_length + fit, *cav1)]))  # 잔존부 자리
    body = body.cut(_box(-50, s0, -50, 50, -L.z1 + 1e-3, L.z1 - 1e-3))  # PIP 관절 자리
    # 손바닥 쪽 정리: PIP 쪽은 소켓 테두리를 x < palm_trim 까지 열고, DIP 쪽은 마이터
    body = body.cut(_box(-50, _palm_trim_x(cfg, L), -50, 0.0, -L.z1 + 1e-3, L.z1 - 1e-3))
    # 마이터는 몸통(옆판 안쪽)만 깎는다: 옆판의 O4 보스를 자르면 핀 구멍이 열린다
    body = body.cut(_palmar_wedge(o4, L.dip_miter_deg, "behind", zh=L.z1 - 1e-3))
    body = body.fuse(_zcyl(o4, Rn, -L.z1, L.z1))  # 코 원통 (옆판에 붙음. 끝마디는 오목면으로 피함)
    body = body.cut(_hole((0.0, 0.0), L.r_press, L.z1 + p.pin_floor_mm, L.z1o + 1))  # 손가락 쪽 바닥을 남긴 막힌 구멍
    body = body.cut(_hole(o4, L.r_press, L.z1, L.z1o + 1))  # 옆판 두 장에만 압입
    body = body.cut(_zcyl(o4, L.r_run, -L.z1, L.z1))  # 코 안쪽은 헐겁게 (긴 압입은 넣는 힘이 너무 큼)
    return body.clean()


def distal_segment(design: ATypeDesign, cfg: ATypeConfig, L: Layout | None = None):
    """끝마디 + 2층 귀 (D 프레임). 구멍: O4(원점), B."""
    L = L or layout(design, cfg)
    f = cfg.finger
    Ld = f.distal_length
    a0, b0 = f.dip_height / 2, f.dip_width / 2
    a1, b1 = f.tip_height / 2, f.tip_width / 2
    rt = min(a1, b1)
    xc = Ld - rt
    secs = [(-1.0, a0, b0), (0.55 * Ld, 0.5 * (a0 + a1), 0.5 * (b0 + b1)), (xc, a1, b1)]
    for t in np.radians([35.0, 65.0, 85.0]):
        secs.append((xc + rt * np.sin(t), a1 * np.cos(t), b1 * np.cos(t)))
    body = _loft(secs)
    xs = L.distal_start
    h_att = 0.75 * a0
    lug_x1 = xs + 6.0
    poly = _hull_points([((0.0, 0.0), L.r_boss), (design.rocker_pin, L.r_boss)], rects=[(xs, lug_x1, -h_att, h_att)])
    body = body.fuse(_both_sides(poly, L.z2, L.z2o))
    body = body.fuse(_box(xs, lug_x1, -h_att, h_att, -L.z2o, L.z2o))
    # 관절: 코 원통을 피하는 오목면, 뒤쪽·1층 자리 비우기, 손바닥 마이터
    zc = L.z1o + cfg.parts.layer_gap_mm
    body = body.cut(_zcyl((0.0, 0.0), L.nose_radius + L.joint_gap, -zc, zc))
    body = body.cut(_box(-50, 0.0, -50, 50, -zc, zc))
    body = body.cut(_palmar_wedge((0.0, 0.0), L.dip_miter_deg, "ahead", zh=zc))  # 귀(2층)는 남김
    for c, r in (((0.0, 0.0), L.r_run), (design.rocker_pin, L.r_press)):
        body = body.cut(_hole(c, r, L.z2, L.z2o + 1))
    return body.clean()


def coupler_link(design: ATypeDesign, cfg: ATypeConfig):
    """커플러 한 개 (자기 프레임: A = 원점, B = (b, 0), z = 0 ~ 두께)."""
    cq = _cq()
    p = cfg.parts
    b, w = design.coupler_length, p.link_width_mm
    r = p.running_hole_mm / 2
    link = (
        cq.Workplane("XY")
        .center(b / 2, 0)
        .slot2D(b + w, w)
        .extrude(p.link_thickness_mm)
        .faces(">Z")
        .workplane()
        .pushPoints([(-b / 2, 0), (b / 2, 0)])
        .hole(2 * r)
    )
    return link.val().clean()


def pin(r: float, z0: float, z1: float):
    return _zcyl((0.0, 0.0), r, z0, z1)


def headed_pin(L: Layout, side: int):
    """A·B 핀 (side = ±1): 2층 안쪽 면에서 커플러 밖까지 + 머리."""
    if side > 0:
        return pin(L.r_pin, L.z2, L.z_head).fuse(pin(L.r_head, L.z_head, L.z_max)).clean()
    return pin(L.r_pin, -L.z_head, -L.z2).fuse(pin(L.r_head, -L.z_max, -L.z_head)).clean()


FIT_COUPON_STEPS_MM = (-0.1, 0.0, 0.1, 0.2, 0.3, 0.4)  # 구멍 지름 − 핀 지름


def fit_coupon(cfg: ATypeConfig):
    """끼워맞춤 시편: 옆판과 같은 두께에 지름이 0.1 mm 씩 커지는 구멍. 모서리를 자른 쪽이 가장 작은 구멍.

    핀이 뻑뻑하게 박히는 구멍 → pin_press_interference_mm = −(그 구멍의 값), 헐겁게 도는 구멍 → pin_running_clearance_mm.
    """
    d, t = cfg.parts.pin_diameter_mm, cfg.parts.plate_thickness_mm
    pitch, w = d + 5.0, d + 7.0
    n = len(FIT_COUPON_STEPS_MM)
    body = _plate([(3.0, 0.0), (n * pitch, 0.0), (n * pitch, w), (0.0, w), (0.0, 3.0)], 0.0, t)
    for i, s in enumerate(FIT_COUPON_STEPS_MM):
        body = body.cut(_zcyl(((i + 0.5) * pitch, w / 2), (d + s) / 2, -1.0, t + 1.0))
    return body


@dataclass(frozen=True)
class PinSpec:
    name: str
    kind: str
    diameter_mm: float
    length_mm: float  # 머리 핀은 머리 아래 길이
    count: int
    press_into: str
    turns_in: str


def pin_list(cfg: ATypeConfig, L: Layout) -> list[PinSpec]:
    """조립에 필요한 금속 핀 (구매·절단용)."""
    d, s = cfg.parts.pin_diameter_mm, cfg.parts.link_sides
    head = f"머리 핀 (머리 φ{2 * L.r_head:g}×{L.z_max - L.z_head:g})"
    return [
        PinSpec("O2 (PIP)", "민 핀", d, L.z2o - L.z1 - cfg.parts.pin_floor_mm, 2, "중간 소켓 옆판", "근위 링 옆판"),
        PinSpec("O4 (DIP)", "민 핀", d, 2 * L.z2o, 1, "중간 소켓 옆판 2장", "끝마디 귀"),
        PinSpec("A", head, d, L.z_head - L.z2, s, "근위 링 옆판", "커플러"),
        PinSpec("B", head, d, L.z_head - L.z2, s, "끝마디 귀", "커플러"),
    ]


# ---------------------------------------------------------------------------
# 모델 · 조립 · 내보내기
# ---------------------------------------------------------------------------
PART_COLORS = {
    "근위 링": "#2a78d6",
    "중간 소켓": "#1baf7a",
    "끝마디": "#eb6834",
    "커플러": "#7a5af5",
    "핀": "#9aa0a6",
}

# 부품 이름 → (형상 키, 프레임, z 이동)
_PART_ORDER = ("근위 링", "중간 소켓", "끝마디", "커플러 +z", "커플러 −z")


@dataclass
class ATypeModel:
    design: ATypeDesign
    cfg: ATypeConfig
    layout: Layout
    parts: dict  # 이름 → (OCC 형상, 프레임 이름)
    pins: list = field(default_factory=list)  # (이름, OCC 형상, 프레임 이름)

    def solids(self) -> dict:
        return {k: v[0] for k, v in self.parts.items()}

    def volumes_mm3(self) -> dict[str, float]:
        return {k: float(v[0].Volume()) for k, v in self.parts.items()}

    def check_valid(self) -> dict[str, bool]:
        return {k: bool(v[0].isValid()) for k, v in self.parts.items()}


def build_model(design: ATypeDesign, cfg: ATypeConfig) -> ATypeModel:
    L = layout(design, cfg)
    link = coupler_link(design, cfg)
    parts = {
        "근위 링": (proximal_ring(design, cfg, L), "P"),
        "중간 소켓": (middle_socket(design, cfg, L), "M"),
        "끝마디": (distal_segment(design, cfg, L), "D"),
        "커플러 +z": (link.translate(_cq().Vector(0, 0, L.z3)), "C"),
    }
    if cfg.parts.link_sides == 2:
        parts["커플러 −z"] = (link.translate(_cq().Vector(0, 0, -L.z3o)), "C")
    r = L.r_pin
    pins = [
        ("핀 O2 +z", pin(r, L.z1 + cfg.parts.pin_floor_mm, L.z2o), "M"),
        ("핀 O2 −z", pin(r, -L.z2o, -L.z1 - cfg.parts.pin_floor_mm), "M"),
        ("핀 O4", pin(r, -L.z2o, L.z2o).translate(_cq().Vector(*design.dip_pivot, 0)), "M"),
        ("핀 A +z", headed_pin(L, 1).translate(_cq().Vector(*design.crank_pin, 0)), "P"),
        ("핀 B +z", headed_pin(L, 1).translate(_cq().Vector(*design.rocker_pin, 0)), "D"),
    ]
    if cfg.parts.link_sides == 2:
        pins += [
            ("핀 A −z", headed_pin(L, -1).translate(_cq().Vector(*design.crank_pin, 0)), "P"),
            ("핀 B −z", headed_pin(L, -1).translate(_cq().Vector(*design.rocker_pin, 0)), "D"),
        ]
    return ATypeModel(design, cfg, L, parts, pins)


def _rz(deg: float) -> np.ndarray:
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    m = np.eye(4)
    m[:2, :2] = [[c, -s], [s, c]]
    return m


def _tr(x: float, y: float, z: float = 0.0) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def frame_matrices(design: ATypeDesign, cfg: ATypeConfig, pip_deg: float) -> dict[str, np.ndarray]:
    """자세(PIP 각)별 각 프레임 → P 프레임(세계) 4x4 변환. 조립 불가 자세면 ValueError."""
    m = simulate(design, cfg.finger, np.array([pip_deg]))
    if not m.valid[0]:
        raise ValueError(f"PIP {pip_deg:.1f}° 에서 링크가 조립되지 않습니다")
    dip = float(m.dip_deg[0])
    M = _rz(-pip_deg)
    D = M @ _tr(*design.dip_pivot) @ _rz(-dip)
    a = m.crank_pin_P[0]
    b = m.rocker_pin_P[0]
    C = _tr(a[0], a[1]) @ _rz(np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0])))
    return {"P": np.eye(4), "M": M, "D": D, "C": C, "dip_deg": dip}


def _location(mat: np.ndarray):
    cq = _cq()
    from OCP.gp import gp_Trsf

    t = gp_Trsf()
    t.SetValues(*[float(v) for v in mat[:3, :].ravel()])
    return cq.Location(t)


def posed_shapes(model: ATypeModel, pip_deg: float, include_pins: bool = False) -> dict:
    mats = frame_matrices(model.design, model.cfg, pip_deg)
    out = {k: shp.moved(_location(mats[fr])) for k, (shp, fr) in model.parts.items()}
    if include_pins:
        out.update({k: shp.moved(_location(mats[fr])) for k, shp, fr in model.pins})
    return out


INTERFERENCE_PAIRS = (
    ("근위 링", "중간 소켓"),
    ("근위 링", "끝마디"),
    ("중간 소켓", "끝마디"),
    ("근위 링", "커플러 +z"),
    ("중간 소켓", "커플러 +z"),
    ("끝마디", "커플러 +z"),
)
# 핀을 박는 부품: 압입이라 일부러 겹친다 → 간섭 검사에서 제외
PRESS_HOST = {"핀 O2": "중간 소켓", "핀 O4": "중간 소켓", "핀 A": "근위 링", "핀 B": "끝마디"}


def pin_pairs(model: ATypeModel) -> list[tuple[str, str]]:
    """핀 ↔ 박히지 않는 부품 쌍."""
    return [(p, k) for p, _, _ in model.pins for k in model.parts if PRESS_HOST[" ".join(p.split()[:2])] != k]


@dataclass
class Interference:
    pip_deg: float
    pair: tuple[str, str]
    volume_mm3: float


def _apart(a, b) -> bool:
    """두 경계 상자가 떨어져 있으면 불리언을 건너뛴다."""
    return (
        a.xmax < b.xmin or b.xmax < a.xmin or a.ymax < b.ymin or b.ymax < a.ymin or a.zmax < b.zmin or b.zmax < a.zmin
    )


def interference_check(model: ATypeModel, pip_values=None, min_volume_mm3: float = 0.01, include_pins: bool = False
) -> list[Interference]:
    """여러 자세에서 부품끼리 겹치는 부피를 계산한다 (OCC 불리언). include_pins 면 핀 ↔ 박히지 않는 부품도 본다."""
    cfg = model.cfg
    if pip_values is None:
        pip_values = np.linspace(cfg.motion.pip_min_deg, cfg.motion.pip_max_deg, 6)
    pairs = list(INTERFERENCE_PAIRS) + (pin_pairs(model) if include_pins else [])
    hits = []
    for pip in pip_values:
        shapes = posed_shapes(model, float(pip), include_pins)
        boxes = {k: s.BoundingBox() for k, s in shapes.items()}
        for a, b in pairs:
            if a not in shapes or b not in shapes or _apart(boxes[a], boxes[b]):
                continue
            common = shapes[a].intersect(shapes[b])
            v = float(common.Volume()) if common is not None else 0.0
            if v > min_volume_mm3:
                hits.append(Interference(float(pip), (a, b), v))
    return hits


def tessellate(shape, tolerance: float = 0.05, angular: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    verts, tris = shape.tessellate(tolerance, angular)
    v = np.array([(p.x, p.y, p.z) for p in verts], dtype=float)
    t = np.array(tris, dtype=np.int64).reshape(-1, 3)
    return v, t


def export_parts(model: ATypeModel, folder, fmt: str = "stl", tolerance: float = 0.02) -> list:
    """부품별 파일 (자기 프레임 그대로). fmt = 'stl' 또는 'step'."""
    from pathlib import Path

    cq = _cq()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    names = {
        "근위 링": "proximal_ring",
        "중간 소켓": "middle_socket",
        "끝마디": "distal_segment",
        "커플러 +z": "coupler",
        "끼워맞춤 시편": "fit_coupon",
    }
    out = []
    for k, fname in names.items():
        if k == "커플러 +z":
            shp = coupler_link(model.design, model.cfg)
        elif k == "끼워맞춤 시편":
            shp = fit_coupon(model.cfg)
        else:
            shp = model.parts[k][0]
        path = folder / f"{fname}.{fmt}"
        if fmt == "stl":
            cq.exporters.export(cq.Workplane().add(shp), str(path), tolerance=tolerance, angularTolerance=0.1)
        else:
            cq.exporters.export(cq.Workplane().add(shp), str(path))
        out.append(path)
    return out


def export_assembly_step(model: ATypeModel, path, pip_deg: float | None = None):
    cq = _cq()
    pip = model.cfg.motion.pip_min_deg if pip_deg is None else pip_deg
    shapes = posed_shapes(model, pip, include_pins=True)
    assy = cq.Assembly(name="a_type_prosthesis")
    for k, shp in shapes.items():
        key = next((c for c in PART_COLORS if k.startswith(c)), "핀")
        assy.add(shp, name=k.replace(" ", "_"), color=cq.Color(PART_COLORS[key]))
    (assy.export if hasattr(assy, "export") else assy.save)(str(path))
    return path
