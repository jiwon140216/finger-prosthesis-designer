"""A형 링크 설계 최적화: 차분진화(전역) → Nelder-Mead(국소 정제) → 상위 k 안.

설계 변수 x = [A_Px, A_Py, B_Dx, B_Dy]  [mm]
    A_P : 근위 링 위 크랭크 핀 (P 프레임, PIP 중심 기준)
    B_D : 의수 끝마디 위 로커 핀 (D 프레임, DIP 힌지 기준)
커플러 길이·조립 모드는 기준 자세(PIP=pip_min, DIP=목표값)에서 정해진다 (kinematics.type_a 참고).

설계군(family)
    크랭크 핀 A 와 로커 핀 B 가 각각 손등(d)/손바닥(p) 중 어느 쪽인지로 4가지 (Ad-Bd, Ad-Bp, Ap-Bd, Ap-Bp).
    물리적으로 다른 기구(밀기형/당김형 등)라 한 번의 탐색에서는 한쪽 군만 나오기 쉬워서 따로 탐색한다.

목적함수 (deg 단위)
    RMS 오차 + 0.5·최대 오차 + w·σ·S
        S = max 1/(c·sin μ) [deg/mm] : 핀 위치·커플러 길이 오차 1 mm 당 DIP 각 오차 (1차 근사)
        σ = 제작 공차 가정 [mm],  w = 강건성 가중치
    조립이 안 되는 자세가 하나라도 있으면 1000 + 조립불가 정도에 비례하는 큰 값.
    제약 위반이 있으면 +10 (실현 가능한 안이 항상 앞에 오도록) + 위반량 비례 벌점.

대안 생성
    1) 4개 설계군 × starts_per_family 번 DE (기본 가중치 w) → Nelder-Mead 정제
    2) 제약을 만족한 군마다 다른 가중치(정확도 우선 w=0, 공차 강건 우선 w=6)로 다시 탐색
       (1)의 최선안을 초기 개체군에 넣은 DE → Nelder-Mead)
    3) 기본 가중치 목적함수로 정렬, 핀 좌표 차이 dedupe_mm 이하인 중복 제거
       → 제약을 만족하는 안 중 상위 top_k. 제약을 못 맞춘 설계군의 최선안은 rejected 로 따로 보고.
"""

from __future__ import annotations

import dataclasses
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import differential_evolution, minimize, minimize_scalar

from ..config import ATypeConfig
from ..kinematics.type_a import (
    ATypeDesign,
    ATypeEvaluation,
    assemblable_coupler_range,
    dip_pivot_position,
    evaluate,
    simulate,
)
from ..measurements import input_warnings
from ..targets import target_dip_deg

# 제약 위반 벌점 가중치 (위반량 1 단위당 목적함수 증가량, deg 환산)
PENALTY_WEIGHTS = {
    "assembly": 1000.0,
    "transmission_deg": 5.0,
    "envelope_mm": 20.0,
    "pivot_clearance_mm": 20.0,
    "dip_range_deg": 5.0,
    "monotonic": 100.0,
    "self_contact_mm": 20.0,
    "crank_length_mm": 20.0,
    "rocker_length_mm": 20.0,
}
INFEASIBLE_OFFSET = 10.0
ASSEMBLY_FAIL_BASE = 1000.0
FINE_SAMPLES = 201  # 최종 평가·보고·공차 해석에 쓰는 PIP 샘플 수

# (크랭크 A 쪽, 로커 B 쪽)
FAMILIES: dict[str, tuple[str, str]] = {
    "Ap-Bd": ("palmar", "dorsal"),
    "Ad-Bp": ("dorsal", "palmar"),
    "Ad-Bd": ("dorsal", "dorsal"),
    "Ap-Bp": ("palmar", "palmar"),
}
FAMILY_LABELS = {
    "Ap-Bd": "밀기형: 크랭크 핀 손바닥쪽 · 로커 핀 손등쪽",
    "Ad-Bp": "당김형: 크랭크 핀 손등쪽 · 로커 핀 손바닥쪽",
    "Ad-Bd": "크랭크 핀 손등쪽 · 로커 핀 손등쪽",
    "Ap-Bp": "크랭크 핀 손바닥쪽 · 로커 핀 손바닥쪽",
}


def mode_label(weight: float, base: float) -> str:
    if abs(weight - base) < 1e-12:
        return "균형"
    return "정확도 우선" if weight < base else "공차 강건 우선"


def assembly_fail_cost(motion) -> float:
    n_bad = int(np.count_nonzero(~motion.valid))
    return ASSEMBLY_FAIL_BASE + 1000.0 * float(np.sum(motion.assembly_excess)) + 10.0 * n_bad


def cost_from_evaluation(ev: ATypeEvaluation, robustness_weight: float = 0.0, sigma_mm: float = 0.0) -> float:
    if not np.all(ev.motion.valid):
        return assembly_fail_cost(ev.motion)
    cost = ev.rms_error_deg + 0.5 * ev.max_abs_error_deg
    # 제작 오차로 생길 DIP 오차의 1차 추정 (σ·민감도). w=0 이면 공칭 오차만 최소화.
    cost += robustness_weight * sigma_mm * ev.max_sensitivity_deg_per_mm
    if not ev.feasible:
        pen = sum(PENALTY_WEIGHTS[k] * val for k, val in ev.violations.items() if k != "assembly")
        cost += INFEASIBLE_OFFSET + pen
    return float(cost)


@dataclass
class _Problem:
    cfg: ATypeConfig
    dip_pivot: tuple[float, float]
    pip_ref: float
    dip_ref: float
    pip_samples: np.ndarray
    robustness_weight: float
    n_eval: int = 0

    def design(self, x) -> ATypeDesign:
        return ATypeDesign.from_reference_pose(
            (x[0], x[1]), (x[2], x[3]), self.dip_pivot, self.pip_ref, self.dip_ref
        )

    def __call__(self, x) -> float:
        self.n_eval += 1
        try:
            d = self.design(x)
        except ValueError:
            return 1e6
        motion = simulate(d, self.cfg.finger, self.pip_samples)
        if not np.all(motion.valid):
            return assembly_fail_cost(motion)
        ev = evaluate(d, self.cfg, self.pip_samples, n_coupler_points=7, motion=motion, compute_tip_error=False)
        return cost_from_evaluation(ev, self.robustness_weight, self.cfg.optimizer.tolerance_sigma_mm)


def family_bounds(cfg: ATypeConfig, family: str) -> list[tuple[float, float]]:
    """설계 변수 [A_Px, A_Py, B_Dx, B_Dy] 의 상하한 [mm]."""
    if family not in FAMILIES:
        raise ValueError(f"알 수 없는 설계군: {family}")
    side_a, side_b = FAMILIES[family]
    f, lim = cfg.finger, cfg.design
    r_ring = f.proximal_height / 2.0 + lim.shell_margin_mm
    r_tip = f.dip_height / 2.0 + lim.shell_margin_mm
    xa = cfg.crank_x_bounds()  # D01 비율, 실측 D05 가 있으면 -D05 로도 제한
    # 로커 핀 x: 음수 쪽(DIP 보다 몸쪽)은 실제 DIP 힌지까지 거리, 양수 쪽은 끝마디 길이에 비례.
    # 링크는 소켓 '옆면' 바깥에 붙는다고 가정하므로, 측면 투영에서 잔존부와 겹치는 것은 간섭이 아니다.
    (dip_x, _), _ = dip_pivot_position(f, lim.dip_end_clearance_mm)
    lo_b, hi_b = lim.rocker_x_range_frac
    xb = (
        lo_b * (dip_x if lo_b < 0 else f.distal_length),
        hi_b * (f.distal_length if hi_b > 0 else dip_x),
    )
    ya = (0.0, r_ring) if side_a == "dorsal" else (-r_ring, 0.0)
    yb = (0.0, r_tip) if side_b == "dorsal" else (-r_tip, 0.0)
    return [xa, ya, xb, yb]


@dataclass
class Candidate:
    rank: int
    family: str
    mode: str  # 균형 / 정확도 우선 / 공차 강건 우선
    x: np.ndarray
    design: ATypeDesign
    cost: float  # 기본 가중치 목적함수 값 (201점 재평가)
    evaluation: ATypeEvaluation  # 촘촘한 샘플(201점)로 다시 계산한 결과
    robustness: dict = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        return self.evaluation.feasible


@dataclass
class OptimizationResult:
    config: ATypeConfig
    candidates: list[Candidate]  # 제약을 모두 만족하는 안 (순위순)
    rejected: list[Candidate]  # 제약을 못 맞춘 설계군의 최선안 (참고용)
    warnings: list[str]
    family_status: dict[str, str]
    n_evaluations: int
    elapsed_s: float


def _perturbed(design: ATypeDesign, e: np.ndarray) -> ATypeDesign:
    return ATypeDesign(
        crank_pin=(design.crank_pin[0] + e[0], design.crank_pin[1] + e[1]),
        rocker_pin=(design.rocker_pin[0] + e[2], design.rocker_pin[1] + e[3]),
        dip_pivot=(design.dip_pivot[0] + e[4], design.dip_pivot[1] + e[5]),
        coupler_length=design.coupler_length + e[6],
        branch=design.branch,
    )


def _max_error(design: ATypeDesign, cfg: ATypeConfig, pip, target) -> float:
    if design.coupler_length <= 0:
        return np.inf
    m = simulate(design, cfg.finger, pip)
    if not np.all(m.valid):
        return np.inf
    return float(np.max(np.abs(m.dip_deg - target)))


def _best_coupler_adjustment(design: ATypeDesign, cfg: ATypeConfig, pip, target, adjust_range_mm: float) -> float:
    """조립 뒤 커플러 길이를 ±adjust_range_mm 안에서 맞췄을 때의 최소 '최대 DIP 오차' (조절해도 안 되면 inf).

    조립되는 길이 구간을 먼저 해석적으로 구해 탐색 범위를 그 안으로 좁힌다. 범위 전체를 그냥 넘기면
    조립 실패가 모두 같은 큰 값이 되어, 조립 가능한 구간이 한쪽 끝에만 있을 때 1차원 탐색이 그 구간을 놓친다
    (Codex 리뷰 지적). 구간 안에서도 다봉일 수 있어 거친 격자로 먼저 고른 뒤 그 주변만 Brent 로 다듬는다.
    """
    if adjust_range_mm <= 0:
        return np.inf
    b0 = design.coupler_length
    lo, hi = assemblable_coupler_range(design, pip)
    eps = 1e-6  # mm. 끝점은 |arg|=1 경계라 반올림으로 조립 실패가 날 수 있어 살짝 안쪽 (물리적으로 무의미한 크기)
    lo = max(lo + eps, b0 - adjust_range_mm, eps)
    hi = min(hi - eps, b0 + adjust_range_mm)
    if not lo < hi:
        return np.inf

    def err(b: float) -> float:
        return _max_error(dataclasses.replace(design, coupler_length=float(b)), cfg, pip, target)

    grid = np.linspace(lo, hi, 9)
    vals = np.array([err(b) for b in grid])
    k = int(np.argmin(vals))
    res = minimize_scalar(
        lambda b: min(err(b), 1e3),
        bounds=(grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]),
        method="bounded",
        options={"xatol": 1e-3},
    )
    return float(min(vals[k], res.fun if res.fun < 1e3 else np.inf))


def tolerance_sensitivity(
    design: ATypeDesign,
    cfg: ATypeConfig,
    sigma_mm: float,
    n: int,
    seed: int = 0,
    adjust_range_mm: float = 1.0,
) -> dict:
    """제작 공차 민감도 (몬테카를로).

    핀 3곳(A, B, O4)의 x·y 와 커플러 길이에 N(0, σ) 오차를 넣고 최대 DIP 오차 분포를 본다.
    '조절 후' 값은 조립 뒤 커플러 길이를 ±adjust_range_mm 안에서 맞춘다고 가정했을 때의 결과
    (턴버클·장공·여러 구멍 등). 핀-구멍 유격(백래시)과 링크 탄성 변형은 포함하지 않는다.
    """
    rng = np.random.default_rng(seed)
    pip = np.linspace(cfg.motion.pip_min_deg, cfg.motion.pip_max_deg, FINE_SAMPLES)  # 공칭 평가와 같은 격자
    target = target_dip_deg(cfg.target, pip)
    tol = cfg.target.tolerance_deg
    raw = np.full(n, np.inf)
    adj = np.full(n, np.inf)
    for i in range(n):
        d = _perturbed(design, rng.normal(0.0, sigma_mm, size=7))
        raw[i] = _max_error(d, cfg, pip, target)
        adj[i] = min(raw[i], _best_coupler_adjustment(d, cfg, pip, target, adjust_range_mm))

    def pct(a, q):
        # 보간 없는 경험적 분위수: 조립 실패(inf)가 많으면 결과도 inf (보간하면 inf−inf=nan 이 됨)
        return float(np.percentile(a, q, method="inverted_cdf"))

    return {
        "sigma_mm": sigma_mm,
        "samples": n,
        "assembly_rate": float(np.mean(np.isfinite(raw))),
        "max_error_p50_deg": pct(raw, 50),
        "max_error_p95_deg": pct(raw, 95),
        "within_tolerance_rate": float(np.mean(raw <= tol)),
        "coupler_adjust_range_mm": adjust_range_mm,
        "adjusted_max_error_p95_deg": pct(adj, 95),
        "adjusted_within_tolerance_rate": float(np.mean(adj <= tol)),
    }


def _global_search(fun, bounds, seed: int, opt, x0=None, maxiter=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        de = differential_evolution(
            fun,
            bounds,
            seed=seed,
            maxiter=maxiter or opt.maxiter,
            popsize=opt.popsize,
            tol=1e-8,
            mutation=(0.5, 1.0),
            recombination=0.7,
            polish=False,
            init="latinhypercube",
            x0=x0,
        )
        loc = _nelder_mead(fun, de.x, bounds)
    if loc.fun <= de.fun:
        return np.asarray(loc.x, dtype=float), float(loc.fun)
    return np.asarray(de.x, dtype=float), float(de.fun)


def _nelder_mead(fun, x0, bounds):
    return minimize(
        fun,
        x0,
        method="Nelder-Mead",
        bounds=bounds,
        options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 4000, "adaptive": True},
    )


def optimize_a_type(cfg: ATypeConfig, progress=None) -> OptimizationResult:
    """A형 링크 설계안 탐색. progress(msg: str) 를 주면 진행 상황을 알린다."""
    t0 = time.perf_counter()
    say = progress or (lambda msg: None)
    opt = cfg.optimizer
    msgs: list[str] = input_warnings(cfg)

    dip_pivot, w = dip_pivot_position(cfg.finger, cfg.design.dip_end_clearance_mm)
    if w:
        msgs.append(w)
    pip_ref = cfg.motion.pip_min_deg
    dip_ref = float(target_dip_deg(cfg.target, pip_ref))
    pip_samples = np.linspace(cfg.motion.pip_min_deg, cfg.motion.pip_max_deg, opt.n_samples)

    def problem(weight: float) -> _Problem:
        return _Problem(cfg, dip_pivot, pip_ref, dip_ref, pip_samples, weight)

    base = problem(opt.robustness_weight)
    n_eval = 0
    raw: list[tuple[str, str, np.ndarray]] = []  # (family, mode, x)
    family_status: dict[str, str] = {}

    fine = np.linspace(cfg.motion.pip_min_deg, cfg.motion.pip_max_deg, FINE_SAMPLES)

    # 1) 설계군별 전역 탐색 (기본 가중치)
    for fi, fam in enumerate(FAMILIES):
        bounds = family_bounds(cfg, fam)
        best_x, best_f = None, np.inf
        for k in range(opt.starts_per_family):
            seed = opt.seed * 7919 + fi * 1000 + k
            say(f"[{fam}] 전역 탐색 {k + 1}/{opt.starts_per_family} (seed={seed})")
            x, fval = _global_search(base, bounds, seed, opt)
            raw.append((fam, "균형", x))
            if fval < best_f:
                best_x, best_f = x, fval
        # 실현 가능 여부는 목적함수 값이 아니라 촘촘한 격자에서 제약을 직접 확인해 판정한다
        # (강건성 항 때문에 제약을 만족해도 목적함수가 INFEASIBLE_OFFSET 보다 클 수 있음).
        try:
            feasible = evaluate(base.design(best_x), cfg, fine, compute_tip_error=False).feasible
        except ValueError:
            feasible = False

        # 2) 제약을 만족한 군은 다른 가중치로 다시 탐색 → 정확도/강건성 대안
        if feasible:
            for j, wgt in enumerate(opt.alt_robustness_weights):
                if abs(wgt - opt.robustness_weight) < 1e-12:
                    continue
                label = mode_label(wgt, opt.robustness_weight)
                say(f"[{fam}] 대안 탐색 ({label}, w={wgt:g})")
                alt = problem(wgt)
                x, _ = _global_search(alt, bounds, seed + 100 * (j + 1), opt, x0=best_x, maxiter=max(1, opt.maxiter // 2))
                n_eval += alt.n_eval
                raw.append((fam, label, x))
    n_eval += base.n_eval

    # 3) 촘촘한 샘플로 재평가 → 기본 목적함수로 정렬 → 중복 제거 → 상위 k
    scored: list[Candidate] = []
    for fam, mode, x in raw:
        try:
            d = base.design(x)
        except ValueError:
            continue
        ev = evaluate(d, cfg, fine)
        c = cost_from_evaluation(ev, opt.robustness_weight, opt.tolerance_sigma_mm)
        scored.append(Candidate(rank=0, family=fam, mode=mode, x=x, design=d, cost=c, evaluation=ev))
    scored.sort(key=lambda c: c.cost)
    cands: list[Candidate] = []
    for c in scored:
        if len(cands) == opt.top_k:
            break
        if c.feasible and all(np.max(np.abs(c.x - p.x)) > opt.dedupe_mm for p in cands):
            cands.append(c)
    # 설계군 상태와 '제약을 못 맞춘 군' 목록은 최종(촘촘한) 평가 기준으로 정한다
    rejected: list[Candidate] = []
    for fam in FAMILIES:
        mine = [c for c in scored if c.family == fam]
        if any(c.feasible for c in mine):
            family_status[fam] = "제약 만족"
        else:
            family_status[fam] = "제약을 만족하는 안 없음"
            if mine:
                rejected.append(mine[0])  # scored 는 비용순 정렬

    for i, c in enumerate(cands, start=1):
        c.rank = i
        say(f"{i}안 제작 공차 민감도 계산 (몬테카를로 {opt.tolerance_samples}회)")
        c.robustness = tolerance_sensitivity(
            c.design,
            cfg,
            opt.tolerance_sigma_mm,
            opt.tolerance_samples,
            seed=opt.seed + i,
            adjust_range_mm=opt.coupler_adjust_range_mm,
        )

    tol = cfg.target.tolerance_deg
    if not cands:
        msgs.append("제약을 모두 만족하는 설계안을 찾지 못했습니다. 치수·운동 범위·제약을 확인하세요.")
    elif not cands[0].evaluation.within_tolerance:
        msgs.append(
            f"최선안의 최대 DIP 오차가 {cands[0].evaluation.max_abs_error_deg:.2f}° 로 허용오차 ±{tol:g}° 를 넘습니다."
        )
    n_ok = sum(1 for c in cands if c.feasible and c.evaluation.within_tolerance)
    if n_ok < opt.top_k:
        msgs.append(f"요청한 {opt.top_k}안 중 제약·허용오차를 모두 만족하는 안은 {n_ok}개입니다.")
    for c in cands:
        r = c.robustness
        if r and r["within_tolerance_rate"] < 0.95:
            msgs.append(
                f"{c.rank}안: 제작 공차 σ={r['sigma_mm']:g} mm 에서 ±{tol:g}° 를 지키는 비율이 "
                f"{r['within_tolerance_rate'] * 100:.0f}% 입니다 (커플러 길이 조절 시 "
                f"{r['adjusted_within_tolerance_rate'] * 100:.0f}%)."
            )

    return OptimizationResult(
        config=cfg,
        candidates=cands,
        rejected=rejected,
        warnings=msgs,
        family_status=family_status,
        n_evaluations=n_eval,
        elapsed_s=time.perf_counter() - t0,
    )
