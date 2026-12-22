"""재료 물성과 하중 경우.

값은 공개 데이터시트의 대표값을 설계용으로 낮춰 잡은 것이다. 실제 출력물은 프린터·설정·방향에 따라
±30% 이상 달라지므로, 시편 인장시험으로 바꿔 넣는 것을 권장한다 (docs/statics_fem.md, 출처 링크도 거기에).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    key: str
    name: str
    youngs_modulus_mpa: float  # E
    poisson: float  # ν
    strength_mpa: float  # 설계 강도 (출력물: XY 방향 인장, 금속: 항복)
    z_strength_factor: float  # 적층(Z) 방향 강도 / XY 강도 (금속은 1)
    note: str
    density_g_cm3: float = 1.0

    @property
    def shear_strength_mpa(self) -> float:
        """폰 미세스 기준 전단 항복 ≈ 0.577 σ_y (금속 핀용)."""
        return 0.577 * self.strength_mpa


MATERIALS: dict[str, Material] = {
    "PLA_FDM": Material(
        "PLA_FDM",
        "PLA (FDM 출력)",
        youngs_modulus_mpa=2300.0,
        poisson=0.35,
        strength_mpa=35.0,  # 데이터시트 UTS 약 50 MPa (사출 시편) → FDM 100% 채움 XY 설계값으로 낮춤
        z_strength_factor=0.5,
        note="FDM 은 층간(Z) 강도가 XY 의 절반 수준. 링크·옆판은 넓은 면을 바닥에 눕혀 출력.",
        density_g_cm3=1.24,
    ),
    "PA12_SLS": Material(
        "PA12_SLS",
        "PA12 (SLS 출력)",
        youngs_modulus_mpa=1650.0,
        poisson=0.40,
        strength_mpa=45.0,  # EOS PA2200 데이터시트 XY 48 MPa
        z_strength_factor=0.85,
        note="SLS 는 방향 차이가 작지만 Z 방향 연신율이 낮다 (취성 파손 주의).",
        density_g_cm3=0.93,
    ),
    # 탄소섬유 강화 필라멘트 둘은 비교용이다. 의수 재료는 아직 정해지지 않았고 기본 하중 경우에는 쓰지 않는다.
    # 데이터시트 값은 건조·풀림(annealing)한 100% 채움 시편 값 → PLA 와 같은 비율(약 0.7)로 낮춘다.
    "PAHT_CF_FDM": Material(
        "PAHT_CF_FDM",
        "PAHT-CF (FDM 출력)",
        youngs_modulus_mpa=3860.0,  # Bambu Lab PAHT-CF TDS V2.0·V3.0, XY (Z 2180)
        poisson=0.35,  # 데이터시트에 없음 → 가정
        strength_mpa=60.0,  # TDS XY 인장 88±7 (V2.0) / 92±7 (V3.0) MPa 중 낮은 값 × 약 0.7
        z_strength_factor=0.5,  # TDS V3.0 Z 47 / XY 92 MPa (V2.0 은 64/88)
        note="나일론 계열이라 물을 먹으면 약해진다. 데이터시트에는 건조 상태 값만 있다. 풀림 처리(80 °C 12 h) 시편 기준.",
        density_g_cm3=1.06,
    ),
    "PETG_CF_FDM": Material(
        "PETG_CF_FDM",
        "PETG-CF (FDM 출력)",
        youngs_modulus_mpa=2460.0,  # Bambu Lab PETG-CF TDS V2.0, XY (Z 1340)
        poisson=0.35,  # 데이터시트에 없음 → 가정
        strength_mpa=40.0,  # TDS XY 인장 59±4 MPa × 약 0.7
        z_strength_factor=0.64,  # TDS Z 38 / XY 59 MPa
        note="물 흡수가 적다 (포화 0.30 %). 풀림 처리(65 °C 8 h) 시편 기준.",
        density_g_cm3=1.25,
    ),
    "SUS304": Material(
        "SUS304",
        "스테인리스 304 (핀)",
        youngs_modulus_mpa=193000.0,
        poisson=0.29,
        strength_mpa=205.0,  # ASTM A276 최소 항복강도
        z_strength_factor=1.0,
        note="핀은 시중 스테인리스 핀(다웰 핀) 사용 가정. 경화 다웰 핀이면 훨씬 강하다.",
        density_g_cm3=7.93,
    ),
}

PIN_MATERIAL = MATERIALS["SUS304"]


@dataclass(frozen=True)
class LoadCase:
    key: str
    name: str
    tip_force_n: float
    material_key: str

    @property
    def material(self) -> Material:
        return MATERIALS[self.material_key]


# 발표자료 기준: 기능형 = FDM, 작업형 = SLS. 하중은 집기(pinch) 손끝 반력.
LOAD_CASES: tuple[LoadCase, ...] = (
    LoadCase("functional", "기능형 (FDM PLA, 손끝 20 N)", 20.0, "PLA_FDM"),
    LoadCase("work", "작업형 (SLS PA12, 손끝 50 N)", 50.0, "PA12_SLS"),
)
LOAD_CASE_BY_KEY = {c.key: c for c in LOAD_CASES}
