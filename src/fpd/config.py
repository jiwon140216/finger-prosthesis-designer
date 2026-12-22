"""입력 데이터: 손가락 치수(D01~D22), 운동 범위, 목표 DIP 곡선, 설계 제약, 최적화 설정.

단위 규약 (입출력)
    길이 mm, 각도 deg, 힘 N.   내부 계산은 각도를 rad 로 바꿔 쓴다.

치수 정의·측정법은 docs/dimensions.md, 항목 목록은 fpd/measurements.py 의 DIMENSIONS.
기본값은 성인 검지의 대략적인 크기이며 실측값이 아니다. 실제 사용 전 반드시 실측값으로 바꿔야 한다.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """입력값이 물리적으로 말이 안 될 때."""


# ---------------------------------------------------------------------------
# 1. 손가락 치수 (D01~D22)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FingerDimensions:
    """캘리퍼스(길이·폭·높이)와 종이띠(둘레)로 재는 손가락 치수 [mm].

    D01~D15 는 다친 손가락(환측), D16~D22 는 반대손 같은 손가락(건측) 에서 잰다.
    길이는 관절 '회전 중심' 사이 거리 (측면 관절 주름 끝의 중간 높이 점). 측정법: docs/dimensions.md
    """

    # --- 환측: 근위지골·PIP (근위 링, PIP 힌지) ---
    proximal_length: float = 42.0  # D01 MCP 중심 → PIP 중심
    proximal_width: float = 19.0  # D02 근위지골 중간 폭
    proximal_height: float = 17.0  # D03 근위지골 중간 높이
    proximal_circumference: float = 57.0  # D04 근위지골 중간 둘레
    ring_zone_length: float = 22.0  # D05 손바닥면: 손가락 뿌리 주름 → PIP 주름 (링을 둘 수 있는 길이)
    pip_width: float = 20.0  # D06 PIP 관절 폭 (최대)
    pip_height: float = 18.0  # D07 PIP 관절 높이 (최대)
    # --- 환측: 잔존부 (중간 소켓) ---
    stump_length: float = 12.0  # D08 PIP 중심 → 잔존부 끝
    stump_width: float = 17.0  # D09 잔존부 시작 폭 (PIP 주름 3 mm 앞)
    stump_height: float = 15.0  # D10 잔존부 시작 높이
    stump_circumference: float = 50.0  # D11 잔존부 시작 둘레
    stump_tip_width: float = 15.0  # D12 잔존부 끝 2 mm 몸쪽 폭
    stump_tip_height: float = 13.0  # D13 잔존부 끝 2 mm 몸쪽 높이
    # --- 환측: MCP (B형 전용, A형 계산에는 안 씀) ---
    mcp_width: float = 22.0  # D14 MCP 관절 폭
    mcp_height: float = 20.0  # D15 MCP 관절 높이
    # --- 건측 (반대손 같은 손가락): 의수가 복원할 목표 크기 ---
    contra_proximal_length: float = 42.0  # D16 MCP 중심 → PIP 중심 (양손 대칭 확인)
    middle_length: float = 25.0  # D17 PIP 중심 → DIP 중심 (= A형 4절 링크 지면 길이)
    distal_length: float = 21.0  # D18 DIP 중심 → 손끝
    dip_width: float = 17.0  # D19 DIP 관절 폭
    dip_height: float = 15.0  # D20 DIP 관절 높이
    tip_width: float = 15.0  # D21 손톱 중간 위치의 손끝 폭
    tip_height: float = 12.0  # D22 손톱 중간 위치의 손끝 높이

    def validate(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
                raise ConfigError(f"finger.{f.name} 는 양수여야 합니다 (현재 {v!r})")
        if not 5.0 <= self.proximal_length <= 80.0:
            raise ConfigError(f"근위지골 길이 D01={self.proximal_length} mm 는 범위(5~80) 밖입니다")
        if self.stump_length >= self.middle_length:
            raise ConfigError(
                f"잔존 길이 D08={self.stump_length} mm 가 중간마디 목표 길이 D17={self.middle_length} mm 이상입니다. "
                "DIP 가 남아 있다면 A형(PIP 구동) 대상이 아닐 수 있습니다."
            )

    @property
    def middle_height(self) -> float:
        """의수 중간 소켓의 바깥 높이 산정용: 잔존부와 DIP 중 큰 쪽."""
        return max(self.stump_height, self.dip_height)


# ---------------------------------------------------------------------------
# 2. 운동 범위·목표 곡선
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MotionRange:
    pip_min_deg: float = 0.0
    pip_max_deg: float = 100.0

    def validate(self) -> None:
        if not (-30.0 <= self.pip_min_deg < self.pip_max_deg <= 130.0):
            raise ConfigError(
                f"PIP 범위가 이상합니다: {self.pip_min_deg} ~ {self.pip_max_deg} deg (−30 ≤ min < max ≤ 130)"
            )


@dataclass(frozen=True)
class TargetSpec:
    """목표 DIP 굽힘각.

    mode = "ratio": DIP = ratio · PIP  (반대손 측정이 없을 때. 기본 2/3, Rijpkema & Girard 1991 의 근사)
    mode = "table": 반대손에서 잰 (PIP, DIP) 쌍을 선형 보간
    """

    mode: str = "ratio"
    ratio: float = 2.0 / 3.0
    table: tuple[tuple[float, float], ...] = ()
    tolerance_deg: float = 5.0

    def validate(self, motion: MotionRange) -> None:
        if self.mode not in ("ratio", "table"):
            raise ConfigError(f"target.mode 는 'ratio' 또는 'table' 이어야 합니다 (현재 {self.mode!r})")
        if self.tolerance_deg <= 0:
            raise ConfigError("target.tolerance_deg 는 양수여야 합니다")
        if self.mode == "ratio" and not (0.0 < self.ratio <= 1.5):
            raise ConfigError(f"target.ratio={self.ratio} 는 (0, 1.5] 범위여야 합니다")
        if self.mode == "table":
            if len(self.table) < 2:
                raise ConfigError("target.table 에는 (PIP, DIP) 점이 2개 이상 필요합니다")
            pips = [p for p, _ in self.table]
            if any(b <= a for a, b in zip(pips, pips[1:])):
                raise ConfigError("target.table 의 PIP 값은 오름차순이어야 합니다")
            if pips[0] > motion.pip_min_deg + 1e-9 or pips[-1] < motion.pip_max_deg - 1e-9:
                raise ConfigError(
                    f"target.table 이 PIP 운동 범위({motion.pip_min_deg}~{motion.pip_max_deg})를 덮지 못합니다 "
                    f"(표 범위 {pips[0]}~{pips[-1]}). 외삽은 하지 않습니다."
                )


# ---------------------------------------------------------------------------
# 3. 설계 제약
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DesignLimits:
    min_transmission_deg: float = 40.0  # 전달각 하한 (그라쇼프보다 우선)
    shell_margin_mm: float = 2.0  # 손가락 표면 밖으로 허용하는 의수 껍데기 두께 (링크 포함)
    min_crank_mm: float = 6.0  # |O2 A| 하한: PIP 힌지 보스와 핀 보스가 겹치지 않게
    min_rocker_mm: float = 5.0  # |O4 B| 하한: DIP 힌지 보스와 핀 보스가 겹치지 않게
    pivot_clearance_mm: float = 3.0  # 커플러 중심선과 PIP/DIP 힌지 중심 사이 최소 거리
    dip_min_deg: float = -5.0  # 과신전 한계
    dip_max_deg: float = 95.0  # 기구적 최대 굽힘
    crank_x_range_frac: tuple[float, float] = (-0.5, 0.0)  # A 핀 x 범위 / D01 (근위 링 위, 하한은 -D05 로도 제한)
    rocker_x_range_frac: tuple[float, float] = (-0.6, 0.4)  # B 핀 x 범위 (음수: ×DIP 힌지 x(기본 D17), 양수: ×D18)
    dip_end_clearance_mm: float = 4.0  # 잔존부 끝 → DIP 힌지 중심 최소 거리 (소켓 벽 + 힌지 보스)

    def validate(self) -> None:
        if not 0 < self.min_transmission_deg < 90:
            raise ConfigError("design.min_transmission_deg 는 0~90 사이여야 합니다")
        if self.dip_min_deg >= self.dip_max_deg:
            raise ConfigError("design.dip_min_deg < dip_max_deg 여야 합니다")
        for name in ("shell_margin_mm", "min_crank_mm", "min_rocker_mm", "pivot_clearance_mm", "dip_end_clearance_mm"):
            if getattr(self, name) < 0:
                raise ConfigError(f"design.{name} 는 0 이상이어야 합니다")
        lo, hi = self.crank_x_range_frac
        if not lo < hi:
            raise ConfigError("design.crank_x_range_frac 는 (작은 값, 큰 값) 순서여야 합니다")
        lo, hi = self.rocker_x_range_frac
        if not lo < hi:
            raise ConfigError("design.rocker_x_range_frac 는 (작은 값, 큰 값) 순서여야 합니다")


# ---------------------------------------------------------------------------
# 4. 최적화 설정
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OptimizerSettings:
    seed: int = 0
    n_samples: int = 41  # 최적화 중 PIP 샘플 수 (보고서는 201점으로 다시 계산)
    starts_per_family: int = 1  # 설계군(크랭크·로커 핀의 손등/손바닥 조합 4가지)마다 DE 시작 횟수
    maxiter: int = 150
    popsize: int = 15
    top_k: int = 3
    dedupe_mm: float = 0.5  # 핀 좌표가 모두 이 값 이하로 다르면 같은 설계로 본다
    # 목적함수 = RMS + 0.5·최대오차 + w·σ·민감도.  w 를 바꿔 '정확도 우선 ↔ 공차에 강함' 대안을 만든다.
    robustness_weight: float = 2.0  # 기본(균형) 가중치
    alt_robustness_weights: tuple[float, ...] = (0.0, 6.0)  # 대안 탐색용 (정확도 우선, 공차 강건 우선)
    tolerance_sigma_mm: float = 0.2  # 제작 공차(핀 위치·커플러 길이) 표준편차 가정
    tolerance_samples: int = 300
    coupler_adjust_range_mm: float = 1.0  # 조립 후 커플러 길이 조절 가능 범위 ± (민감도 해석용)

    def validate(self) -> None:
        if self.n_samples < 5:
            raise ConfigError("optimizer.n_samples 는 5 이상이어야 합니다")
        if self.seed < 0:
            raise ConfigError("optimizer.seed 는 0 이상이어야 합니다")
        if self.top_k < 1 or self.starts_per_family < 1 or self.maxiter < 1 or self.popsize < 5:
            raise ConfigError("optimizer 설정값이 너무 작습니다")
        if self.robustness_weight < 0 or any(w < 0 for w in self.alt_robustness_weights):
            raise ConfigError("optimizer.robustness_weight 는 0 이상이어야 합니다")
        if self.tolerance_sigma_mm < 0 or self.tolerance_samples < 1 or self.coupler_adjust_range_mm < 0:
            raise ConfigError("optimizer 공차 해석 설정이 이상합니다")


# ---------------------------------------------------------------------------
# 5. 부품 치수 (3D 모델·강도 계산)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PartSettings:
    """링크·옆판·핀·껍데기 치수 [mm]. 3D 모델(fpd.cad)과 정역학·FEM(fpd.statics, fpd.fem)이 같은 값을 쓴다.

    옆판 구조 (손가락 양옆, 안쪽부터): 1층 = 중간 소켓 옆판(PIP·DIP 힌지), 2층 = 근위 링 옆판·끝마디 귀(lug),
    3층 = 커플러. 그래서 손가락 폭 + 2 x (옆판 2장 + 커플러 + 틈) 만큼 넓어진다.
    """

    pin_diameter_mm: float = 3.0  # 핀(스테인리스) 지름. 구멍 지름은 아래 헐거움·압입 값으로 정함 (2 mm 는 FEM 에서 끝마디 귀 강도 부족)
    link_width_mm: float = 7.0  # 커플러 폭 (양끝 반원 지름과 같음)
    link_thickness_mm: float = 2.0  # 커플러 두께 (측면 방향)
    plate_thickness_mm: float = 2.0  # 옆판·귀 두께
    edge_margin_mm: float = 3.0  # 핀 구멍 가장자리 → 보스 바깥 (보스 반지름 = 핀/2 + 이 값)
    fit_clearance_mm: float = 0.3  # 손가락 표면 ↔ 링·소켓 안쪽 틈
    shell_wall_mm: float = 1.6  # 링·소켓 벽 두께
    layer_gap_mm: float = 0.3  # 옆판 층 사이 틈 (마찰·출력 공차)
    link_sides: int = 2  # 커플러 개수 (양쪽 = 2, 한쪽 = 1)
    # --- 핀 끼워맞춤·고정 (아래 값은 모두 가정. 끼워맞춤 시편 fit_coupon.stl 을 출력해 자기 프린터 값으로 바꿀 것) ---
    pin_running_clearance_mm: float = 0.2  # 도는 구멍 지름 = 핀 지름 + 이 값
    pin_press_interference_mm: float = 0.05  # 압입 구멍 지름 = 핀 지름 − 이 값 (구멍이 작게 나오는 프린터면 음수 가능)
    pin_head_margin_mm: float = 1.0  # 머리 핀(A·B)의 머리 반지름 − 핀 반지름
    pin_head_height_mm: float = 1.0  # 머리 핀(A·B)의 머리 두께
    pin_floor_mm: float = 0.8  # PIP 핀(O2) 구멍의 손가락 쪽 바닥 두께 (핀이 손가락 쪽으로 못 나오게)
    ring_relief_clearance_mm: float = 0.5  # 최대 굽힘에서 근위 링 앞 모따기와 소켓 사이 틈

    @property
    def boss_radius_mm(self) -> float:
        return self.pin_diameter_mm / 2.0 + self.edge_margin_mm

    @property
    def running_hole_mm(self) -> float:
        """핀이 도는 구멍의 지름."""
        return self.pin_diameter_mm + self.pin_running_clearance_mm

    @property
    def press_hole_mm(self) -> float:
        """핀을 눌러 박는 구멍의 지름."""
        return self.pin_diameter_mm - self.pin_press_interference_mm

    def validate(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "pin_press_interference_mm":
                if not -0.5 <= v <= 0.3:
                    raise ConfigError(f"parts.pin_press_interference_mm 는 -0.5~0.3 이어야 합니다 (현재 {v})")
                continue
            if f.name == "link_sides":
                if v not in (1, 2):
                    raise ConfigError("parts.link_sides 는 1 또는 2 여야 합니다")
            elif v <= 0:
                raise ConfigError(f"parts.{f.name} 는 양수여야 합니다 (현재 {v})")
        if self.link_width_mm <= self.running_hole_mm + 1.0:
            raise ConfigError("parts.link_width_mm 는 핀 구멍 지름 + 1 mm 보다 커야 합니다 (구멍 양옆 살 0.5 mm 이상)")
        if self.press_hole_mm >= self.running_hole_mm:
            raise ConfigError("parts: 압입 구멍이 도는 구멍보다 작아야 합니다 (pin_press_interference_mm, pin_running_clearance_mm)")
        if self.plate_thickness_mm - self.pin_floor_mm < 0.8 - 1e-9:
            raise ConfigError("parts.plate_thickness_mm 는 pin_floor_mm + 0.8 mm 이상이어야 합니다 (PIP 핀이 박히는 깊이)")


# ---------------------------------------------------------------------------
# 6. 강도 해석 설정
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AnalysisSettings:
    required_safety_factor: float = 2.0  # 출력 부품 정적 안전계수 목표 (FDM 이방성·결함을 감안)
    tip_force_angle_deg: float = 0.0  # 손끝 하중 방향: 0 = 손끝 바닥면에 수직(손등 쪽으로 미는 집기 반력), + 면 손끝→몸쪽 성분
    fem_mesh_size_mm: float = 2.0  # FEM 기본 요소 크기 (끝마디 몸통 등 응력이 낮은 곳)
    fem_hole_mesh_size_mm: float = 0.4  # 핀 구멍 주변 요소 크기 (응력 집중)

    def validate(self) -> None:
        if self.required_safety_factor < 1.0:
            raise ConfigError("analysis.required_safety_factor 는 1 이상이어야 합니다")
        if not -60.0 <= self.tip_force_angle_deg <= 60.0:
            raise ConfigError("analysis.tip_force_angle_deg 는 -60~60° 범위여야 합니다")
        if not 0.1 <= self.fem_hole_mesh_size_mm <= self.fem_mesh_size_mm <= 5.0:
            raise ConfigError("analysis: 0.1 ≤ fem_hole_mesh_size_mm ≤ fem_mesh_size_mm ≤ 5 이어야 합니다")


# ---------------------------------------------------------------------------
# 전체 설정
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ATypeConfig:
    finger: FingerDimensions = field(default_factory=FingerDimensions)
    motion: MotionRange = field(default_factory=MotionRange)
    target: TargetSpec = field(default_factory=TargetSpec)
    design: DesignLimits = field(default_factory=DesignLimits)
    optimizer: OptimizerSettings = field(default_factory=OptimizerSettings)
    parts: PartSettings = field(default_factory=PartSettings)
    analysis: AnalysisSettings = field(default_factory=AnalysisSettings)
    # YAML 에 값이 없어서 기본값(실측 아님)을 쓴 치수 항목 이름. 비교·저장에서는 제외.
    defaulted_finger_fields: tuple[str, ...] = field(default=(), compare=False)

    def validate(self) -> "ATypeConfig":
        self.finger.validate()
        self.motion.validate()
        self.target.validate(self.motion)
        self.design.validate()
        self.optimizer.validate()
        self.parts.validate()
        self.analysis.validate()
        unknown = set(self.defaulted_finger_fields) - {f.name for f in fields(FingerDimensions)}
        if unknown:
            raise ConfigError(f"defaulted_finger_fields 에 알 수 없는 항목: {sorted(unknown)}")
        lo, hi = self.crank_x_bounds()
        if not lo < hi:
            raise ConfigError(
                f"크랭크 핀 x 범위가 비었습니다 ({lo:.1f} ~ {hi:.1f} mm). "
                "design.crank_x_range_frac 또는 링 자리 길이 D05 를 확인하세요."
            )
        return self

    @property
    def ring_zone_measured(self) -> bool:
        return "ring_zone_length" not in self.defaulted_finger_fields

    def crank_x_bounds(self) -> tuple[float, float]:
        """크랭크 핀 x 범위 [mm] (P 프레임, PIP 중심 기준).

        근위 링·옆판 위에 있어야 하므로 D01 비율로 정하고, 링 자리 길이 D05 를 실제로 쟀다면
        손가락 뿌리 주름(물갈퀴)보다 몸쪽으로는 못 가게 -D05 로도 제한한다 (기본값이면 제한하지 않음).
        """
        f, frac = self.finger, self.design.crank_x_range_frac
        lo, hi = frac[0] * f.proximal_length, frac[1] * f.proximal_length
        if self.ring_zone_measured:
            lo = max(lo, -f.ring_zone_length)
        return lo, hi

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # 어떤 치수가 실측이 아니었는지 함께 저장 (다시 불러와도 '기본값' 표시가 유지되도록)
        d["defaulted_finger_fields"] = list(self.defaulted_finger_fields)
        d["target"]["table"] = [list(p) for p in self.target.table]
        d["design"]["crank_x_range_frac"] = list(self.design.crank_x_range_frac)
        d["design"]["rocker_x_range_frac"] = list(self.design.rocker_x_range_frac)
        d["optimizer"]["alt_robustness_weights"] = list(self.optimizer.alt_robustness_weights)
        return d


_SECTIONS = {
    "finger": FingerDimensions,
    "motion": MotionRange,
    "target": TargetSpec,
    "design": DesignLimits,
    "optimizer": OptimizerSettings,
    "parts": PartSettings,
    "analysis": AnalysisSettings,
}


_PAIR_FIELDS = ("crank_x_range_frac", "rocker_x_range_frac")


def _number(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} 는 숫자여야 합니다 (현재 {value!r})")
    v = float(value)
    if not math.isfinite(v):
        raise ConfigError(f"{where} 가 유한한 숫자가 아닙니다 (현재 {value!r})")
    return v


def _coerce(section: str, name: str, default, value):
    where = f"{section}.{name}"
    if name == "table":
        if value is None:
            return ()
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where} 는 [[PIP, DIP], ...] 목록이어야 합니다")
        rows = []
        for row in value:
            if not isinstance(row, (list, tuple)) or len(row) != 2:
                raise ConfigError(f"{where} 의 각 줄은 [PIP, DIP] 두 값이어야 합니다 (현재 {row!r})")
            rows.append((_number(row[0], where), _number(row[1], where)))
        return tuple(rows)
    if name in _PAIR_FIELDS:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ConfigError(f"{where} 는 [최솟값, 최댓값] 두 값이어야 합니다 (현재 {value!r})")
        return (_number(value[0], where), _number(value[1], where))
    if isinstance(default, tuple):
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where} 는 목록이어야 합니다 (현재 {value!r})")
        return tuple(_number(v, where) for v in value)
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ConfigError(f"{where} 는 true/false 여야 합니다 (현재 {value!r})")
        return value
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where} 는 정수여야 합니다 (현재 {value!r})")
        return value
    if isinstance(default, float):
        return _number(value, where)
    if isinstance(default, str):
        if not isinstance(value, str):
            raise ConfigError(f"{where} 는 문자열이어야 합니다 (현재 {value!r})")
        return value
    return value


def _build(cls, data, section: str):
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"[{section}] 항목은 '이름: 값' 형태여야 합니다 (현재 {type(data).__name__})")
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ConfigError(f"[{section}] 알 수 없는 항목: {sorted(unknown)}. 가능한 항목: {sorted(known)}")
    kwargs = {name: _coerce(section, name, known[name].default, value) for name, value in data.items()}
    return cls(**kwargs)


def config_from_dict(raw: dict[str, Any]) -> ATypeConfig:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError("설정 최상위는 '항목: 값' 형태(dict)여야 합니다")
    raw = dict(raw)
    raw.pop("units", None)  # 문서화용 항목
    # result.json 의 config 를 다시 쓸 때: 이전에 기본값이었던 치수 목록 (사람이 쓰는 YAML 에는 보통 없음)
    prev_defaulted = raw.pop("defaulted_finger_fields", None) or []
    if not isinstance(prev_defaulted, (list, tuple)) or not all(isinstance(v, str) for v in prev_defaulted):
        raise ConfigError("defaulted_finger_fields 는 항목 이름 목록이어야 합니다")
    bad = set(prev_defaulted) - {f.name for f in fields(FingerDimensions)}
    if bad:
        raise ConfigError(f"defaulted_finger_fields 에 알 수 없는 항목: {sorted(bad)}")
    unknown = set(raw) - set(_SECTIONS)
    if unknown:
        raise ConfigError(f"알 수 없는 최상위 항목: {sorted(unknown)}")
    parts = {name: _build(cls, raw.get(name), name) for name, cls in _SECTIONS.items()}
    given = raw.get("finger") or {}
    defaulted = tuple(
        f.name for f in fields(FingerDimensions) if f.name not in given or f.name in prev_defaulted
    )
    return ATypeConfig(**parts, defaulted_finger_fields=defaulted).validate()


def load_config(path: str | Path) -> ATypeConfig:
    try:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: YAML 문법 오류 — {e}") from e
    except UnicodeDecodeError as e:
        raise ConfigError(f"{path}: UTF-8 텍스트 파일이 아닙니다") from e
    return config_from_dict(raw)


def default_config() -> ATypeConfig:
    """모든 치수가 기본값(실측 아님)인 설정."""
    all_fields = tuple(f.name for f in fields(FingerDimensions))
    return ATypeConfig(defaulted_finger_fields=all_fields).validate()
