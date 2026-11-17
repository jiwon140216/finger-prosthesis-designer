"""평면 4절 링크 위치·속도 해석 (프로이덴슈타인 방정식).

표기 (Norton, *Design of Machinery* 와 같음)
---------------------------------------------
    O2 : 입력 링크(크랭크) 고정 피벗,   O4 : 출력 링크(로커) 고정 피벗
    a = |O2 A|  입력 링크          b = |A B|   커플러
    c = |O4 B|  출력 링크          d = |O2 O4| 고정 링크(지면)
    θ2, θ3, θ4 : 지면 방향(O2→O4)을 0 으로 하여 반시계(CCW)로 잰 각 [rad]

벡터 루프 (O2→A→B 와 O2→O4→B 가 같은 점 B 에 도달):

    a·e^{iθ2} + b·e^{iθ3} − c·e^{iθ4} − d = 0

b·e^{iθ3} 를 남기고 양변 크기의 제곱을 취해 θ3 를 지우면

    K1·cos θ4 − K2·cos θ2 + K3 = cos(θ2 − θ4)              (프로이덴슈타인 식)
    K1 = d/a,  K2 = d/c,  K3 = (a² − b² + c² + d²) / (2ac)

θ2 가 주어지면 위 식은 P·cos θ4 + Q·sin θ4 + R = 0 꼴이 된다.

    P = K1 − cos θ2,   Q = −sin θ2,   R = K3 − K2·cos θ2
    θ4 = atan2(Q, P) + σ·acos(−R / √(P² + Q²)),   σ = ±1 (조립 모드)

|−R/√(P²+Q²)| > 1 이면 그 θ2 에서 링크가 조립되지 않는다 (실근 없음).
교과서의 반각 치환형 (A t² + B t + C = 0, t = tan(θ4/2)) 과 같은 해이며,
tests/test_fourbar.py 가 반각형·원 교차(기하) 해와 수치적으로 대조한다.
σ 는 acos 인자가 ±1 (토글 위치) 을 지나지 않는 한 같은 조립 모드를 계속 가리킨다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import wrap_to_pi


def freudenstein_coefficients(a: float, b: float, c: float, d: float) -> tuple[float, float, float]:
    """프로이덴슈타인 계수 K1, K2, K3."""
    if min(a, b, c, d) <= 0:
        raise ValueError(f"링크 길이는 모두 양수여야 합니다: a={a}, b={b}, c={c}, d={d}")
    k1 = d / a
    k2 = d / c
    k3 = (a * a - b * b + c * c + d * d) / (2.0 * a * c)
    return k1, k2, k3


@dataclass(frozen=True)
class OutputAngleSolution:
    theta4: np.ndarray  # rad, 조립 불가 지점은 nan
    valid: np.ndarray  # bool, 조립 가능 여부
    acos_arg: np.ndarray  # −R/√(P²+Q²); |값| ≤ 1 이어야 조립 가능

    @property
    def assembly_excess(self) -> np.ndarray:
        """조립 불가 정도: max(0, |arg| − 1). 최적화 벌점에 쓰는 연속량."""
        return np.maximum(0.0, np.abs(self.acos_arg) - 1.0)


def output_angle_roots(theta2, a: float, b: float, c: float, d: float):
    """두 조립 모드의 θ4 후보 {+1: θ4⁺, −1: θ4⁻} 와 acos 인자를 돌려준다.

    |arg| > 1 인 곳(조립 불가)은 arg 를 ±1 로 잘라 계산한 값이므로 쓰기 전에 arg 를 확인할 것.
    """
    k1, k2, k3 = freudenstein_coefficients(a, b, c, d)
    th2 = np.asarray(theta2, dtype=float)
    p = k1 - np.cos(th2)
    q = -np.sin(th2)
    r = k3 - k2 * np.cos(th2)
    rho = np.hypot(p, q)
    with np.errstate(divide="ignore", invalid="ignore"):
        arg = np.where(rho > 1e-12, -r / rho, np.inf)
    psi = np.arccos(np.clip(arg, -1.0, 1.0))
    phi = np.arctan2(q, p)
    return {1: wrap_to_pi(phi + psi), -1: wrap_to_pi(phi - psi)}, arg


def solve_output_angle(theta2, a: float, b: float, c: float, d: float, branch: int) -> OutputAngleSolution:
    """입력각 θ2 → 출력각 θ4 (프로이덴슈타인 식의 닫힌 해).

    branch(σ) 는 +1 또는 −1. 같은 σ 는 같은 조립 모드(open / crossed 중 하나)이다.
    """
    if branch not in (1, -1):
        raise ValueError("branch 는 +1 또는 -1 이어야 합니다")
    roots, arg = output_angle_roots(theta2, a, b, c, d)
    valid = np.abs(arg) <= 1.0
    theta4 = np.where(valid, roots[branch], np.nan)
    return OutputAngleSolution(theta4=theta4, valid=valid, acos_arg=arg)


def coupler_angle(theta2, theta4, a: float, c: float, d: float) -> np.ndarray:
    """θ3: A(=a·e^{iθ2}) 에서 B(=d + c·e^{iθ4}) 로 향하는 커플러 방향각."""
    th2 = np.asarray(theta2, dtype=float)
    th4 = np.asarray(theta4, dtype=float)
    bx = d + c * np.cos(th4) - a * np.cos(th2)
    by = c * np.sin(th4) - a * np.sin(th2)
    return np.arctan2(by, bx)


def transmission_angle(theta3, theta4) -> np.ndarray:
    """전달각 μ ∈ [0, π]: 커플러와 출력 링크 사이의 각.

    반환값은 '유효 전달각' min(μ, π − μ) ∈ [0, π/2]. 90° 가 이상적, 40° 미만은 힘 전달이 나쁘다.
    """
    mu = np.abs(wrap_to_pi(np.asarray(theta3) - np.asarray(theta4)))
    return np.minimum(mu, np.pi - mu)


def velocity_ratio(theta2, theta3, theta4, a: float, c: float) -> np.ndarray:
    """ω4/ω2 = (a/c)·sin(θ2 − θ3) / sin(θ4 − θ3).

    벡터 루프를 시간 미분하고 e^{−iθ3} 를 곱한 뒤 허수부를 취해 얻는다.
    sin(θ4 − θ3) = 0 (토글) 에서 발산한다.
    """
    th2, th3, th4 = (np.asarray(x, dtype=float) for x in (theta2, theta3, theta4))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a / c) * np.sin(th2 - th3) / np.sin(th4 - th3)


@dataclass(frozen=True)
class GrashofResult:
    s_plus_l: float
    p_plus_q: float
    is_grashof: bool
    kind: str


def grashof(a: float, b: float, c: float, d: float) -> GrashofResult:
    """그라쇼프 분류.

    주의: A형 의수처럼 크랭크·로커가 모두 100° 안팎만 움직이는 경우 '완전 회전' 은 필요 없다.
    그라쇼프 여부보다 '운동 범위 전체에서 조립 가능 + 전달각 확보' 가 실제 판정 기준이다.
    여기서는 참고 정보로만 돌려준다.
    """
    links = {"a(입력)": a, "b(커플러)": b, "c(출력)": c, "d(지면)": d}
    vals = sorted(links.values())
    s, p, q, l = vals
    sl, pq = s + l, p + q
    tol = 1e-9 * max(vals)
    if abs(sl - pq) <= tol:
        return GrashofResult(sl, pq, True, "change-point (S+L = P+Q, 특이 자세 있음)")
    if sl > pq:
        return GrashofResult(sl, pq, False, "non-Grashof (3중 로커, 완전 회전 링크 없음)")
    shortest = min(links, key=links.get)
    kind = {
        "a(입력)": "Grashof crank-rocker (입력 링크가 완전 회전 가능)",
        "c(출력)": "Grashof rocker-crank (출력 링크가 완전 회전 가능)",
        "d(지면)": "Grashof double-crank",
        "b(커플러)": "Grashof double-rocker (커플러만 완전 회전)",
    }[shortest]
    return GrashofResult(sl, pq, True, kind)
