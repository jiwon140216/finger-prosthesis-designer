"""손가락 치수 목록(D01~D22)과 측정값 자동 점검.

DIMENSIONS 는 보고서·문서·입력 템플릿이 함께 쓰는 '치수 정의의 단일 출처' 이다.
check_measurements() 는 오류가 아니라 '다시 재 보세요' 수준의 경고를 돌려준다
(사람 손가락은 개인차가 커서, 범위를 벗어났다고 계산을 막지는 않는다).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

from .config import ATypeConfig, FingerDimensions


@dataclass(frozen=True)
class DimSpec:
    code: str
    field: str
    name: str
    side: str  # 환측 / 건측
    tool: str  # 캘리퍼스 / 종이띠
    how: str  # 재는 법 (한 줄)
    used_for: str  # 프로그램에서 쓰는 곳
    a_type: bool  # A형 운동학 계산에 직접 들어가는지


DIMENSIONS: tuple[DimSpec, ...] = (
    DimSpec("D01", "proximal_length", "근위지골 길이", "환측", "캘리퍼스",
            "측면에서 MCP 중심점 → PIP 중심점 (손가락 편 상태)", "크랭크 핀 탐색 범위, 외곽 검사, 자기 간섭", True),
    DimSpec("D02", "proximal_width", "근위지골 중간 폭", "환측", "캘리퍼스",
            "D01 의 가운데에서 좌우 폭", "3D: 근위 링 내경", False),
    DimSpec("D03", "proximal_height", "근위지골 중간 높이", "환측", "캘리퍼스",
            "D02 와 같은 위치에서 손등-손바닥 높이", "크랭크 핀 범위, 외곽 검사, 3D 링", True),
    DimSpec("D04", "proximal_circumference", "근위지골 중간 둘레", "환측", "종이띠",
            "D02 와 같은 위치를 종이띠로 한 바퀴 → 펴서 캘리퍼스로", "3D: 링 내경 맞춤(착용 여유), D02·D03 검증", False),
    DimSpec("D05", "ring_zone_length", "링 자리 길이", "환측", "캘리퍼스",
            "손바닥면에서 손가락 뿌리 주름 → PIP 주름", "크랭크 핀 x 범위, 3D: 링 길이", True),
    DimSpec("D06", "pip_width", "PIP 관절 폭", "환측", "캘리퍼스",
            "PIP 관절에서 가장 넓은 좌우 폭", "3D: PIP 힌지 간격", False),
    DimSpec("D07", "pip_height", "PIP 관절 높이", "환측", "캘리퍼스",
            "PIP 관절에서 손등-손바닥 최대 높이", "외곽 검사 (관절부)", True),
    DimSpec("D08", "stump_length", "잔존부 길이", "환측", "캘리퍼스",
            "측면에서 PIP 중심점 → 잔존부 끝 (살 포함)", "소켓 깊이, DIP 힌지 위치 가능 여부", True),
    DimSpec("D09", "stump_width", "잔존부 시작 폭", "환측", "캘리퍼스",
            "PIP 주름에서 3 mm 손끝 쪽, 좌우 폭", "3D: 소켓 입구 내경", False),
    DimSpec("D10", "stump_height", "잔존부 시작 높이", "환측", "캘리퍼스",
            "D09 와 같은 위치, 손등-손바닥 높이", "중간 소켓 외곽, 3D 소켓", True),
    DimSpec("D11", "stump_circumference", "잔존부 시작 둘레", "환측", "종이띠",
            "D09 와 같은 위치를 종이띠로 한 바퀴", "3D: 소켓 맞춤, D09·D10 검증", False),
    DimSpec("D12", "stump_tip_width", "잔존부 끝 폭", "환측", "캘리퍼스",
            "잔존부 끝에서 2 mm 몸쪽, 좌우 폭", "3D: 소켓 테이퍼, 끼울 수 있는지", False),
    DimSpec("D13", "stump_tip_height", "잔존부 끝 높이", "환측", "캘리퍼스",
            "D12 와 같은 위치, 손등-손바닥 높이", "3D: 소켓 테이퍼, 끼울 수 있는지", False),
    DimSpec("D14", "mcp_width", "MCP 관절 폭", "환측", "캘리퍼스",
            "주먹을 쥐었을 때 너클(중수골 머리) 좌우 폭", "B형 힌지, 링이 넘어가는지", False),
    DimSpec("D15", "mcp_height", "MCP 관절 높이", "환측", "캘리퍼스",
            "손가락 편 상태, 너클 꼭대기 ↔ 손바닥면 높이", "B형 힌지", False),
    DimSpec("D16", "contra_proximal_length", "건측 근위지골 길이", "건측", "캘리퍼스",
            "D01 과 같은 방법 (반대손)", "양손 대칭 확인, B형 목표 길이", False),
    DimSpec("D17", "middle_length", "건측 중간마디 길이", "건측", "캘리퍼스",
            "측면에서 PIP 중심점 → DIP 중심점", "★ 4절 링크 지면 길이 d (DIP 힌지 위치)", True),
    DimSpec("D18", "distal_length", "건측 끝마디 길이", "건측", "캘리퍼스",
            "측면에서 DIP 중심점 → 손끝 (살 포함)", "손끝 궤적, 로커 핀 범위", True),
    DimSpec("D19", "dip_width", "건측 DIP 관절 폭", "건측", "캘리퍼스",
            "DIP 관절에서 가장 넓은 좌우 폭", "3D: DIP 힌지 간격", False),
    DimSpec("D20", "dip_height", "건측 DIP 관절 높이", "건측", "캘리퍼스",
            "DIP 관절에서 손등-손바닥 최대 높이", "로커 핀 범위, 외곽 검사", True),
    DimSpec("D21", "tip_width", "건측 손끝 폭", "건측", "캘리퍼스",
            "손톱 길이의 가운데 위치에서 좌우 폭", "3D: 의수 끝마디 모양", False),
    DimSpec("D22", "tip_height", "건측 손끝 높이", "건측", "캘리퍼스",
            "D21 과 같은 위치에서 손톱 ↔ 손끝 살 높이", "3D: 의수 끝마디 모양", False),
)

BY_FIELD = {d.field: d for d in DIMENSIONS}


def ellipse_perimeter(width: float, height: float) -> float:
    """라마누잔 근사 타원 둘레 (폭·높이 = 장·단축 전체 길이)."""
    a, b = width / 2.0, height / 2.0
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def label(field_name: str) -> str:
    d = BY_FIELD[field_name]
    return f"{d.code} {d.name}"


def check_measurements(f: FingerDimensions, defaulted: tuple[str, ...] | set[str] = ()) -> list[str]:
    """측정 실수·특이 체형을 잡는 점검. 돌려준 문장은 보고서 '확인할 점' 에 들어간다.

    defaulted 에 든 치수(실측이 아닌 기본값)가 끼어 있는 점검은 건너뛴다.
    재지도 않은 값과 비교해 '다시 재라' 고 하면 안 되기 때문.
    """
    out: list[str] = []
    skip = set(defaulted)

    def measured(*names: str) -> bool:
        return not (skip & set(names))

    def exceeds(big: str, small: str, margin: float) -> bool:
        """두 실측값을 비교: big 이 small + margin 보다 큰가 (둘 중 하나라도 기본값이면 비교하지 않음).
        폭·높이는 서로 독립된 측정이므로 각각 따로 판정한다 (한쪽이 기본값이라고 다른 쪽까지 숨기지 않게)."""
        return measured(big, small) and getattr(f, big) > getattr(f, small) + margin

    # 1) 둘레 ↔ 폭·높이: 손가락 단면은 손바닥 쪽이 납작해 타원과 몇 % 다를 수 있으므로 10% 를 기준으로.
    for c_field, w_field, h_field in (
        ("proximal_circumference", "proximal_width", "proximal_height"),
        ("stump_circumference", "stump_width", "stump_height"),
    ):
        if not measured(c_field, w_field, h_field):
            continue
        c = getattr(f, c_field)
        est = ellipse_perimeter(getattr(f, w_field), getattr(f, h_field))
        rel = (c - est) / est
        if abs(rel) > 0.10:
            out.append(
                f"{label(c_field)} {c:g} mm 가 {label(w_field)}·{label(h_field)} 로 계산한 타원 둘레 {est:.1f} mm 와 "
                f"{rel * 100:+.0f}% 다릅니다. 둘 중 하나를 다시 재 주세요."
            )

    # 2) 양손 대칭: 건측으로 목표 길이(D17, D18)를 잡으므로 차이가 크면 가정이 흔들린다.
    rel = (f.proximal_length - f.contra_proximal_length) / f.contra_proximal_length
    if measured("proximal_length", "contra_proximal_length") and abs(rel) > 0.08:
        out.append(
            f"양손 근위지골 길이가 {rel * 100:+.0f}% 다릅니다 (D01 {f.proximal_length:g} / D16 {f.contra_proximal_length:g} mm). "
            "건측 기준 목표 길이(D17, D18)가 이 손에 맞지 않을 수 있습니다."
        )

    # 3) 잔존부가 끝으로 갈수록 굵으면 통짜 소켓은 끼울 수 없다.
    if exceeds("stump_tip_width", "stump_width", 0.5) or exceeds("stump_tip_height", "stump_height", 0.5):
        out.append(
            "잔존부 끝(D12·D13)이 시작(D09·D10)보다 굵습니다. 통짜 소켓은 끼울 수 없어 분할형·유연 소재 소켓이 필요합니다."
        )

    # 4) 링 자리
    if measured("ring_zone_length") and f.ring_zone_length < 12.0:
        out.append(f"링 자리 길이 D05={f.ring_zone_length:g} mm 가 짧아 근위 링이 흔들릴 수 있습니다 (권장 12 mm 이상).")
    if measured("ring_zone_length", "proximal_length") and f.ring_zone_length >= f.proximal_length:
        out.append(
            f"링 자리 길이 D05={f.ring_zone_length:g} mm 가 근위지골 길이 D01={f.proximal_length:g} mm 이상입니다. "
            "손바닥 주름 사이를 쟀는지 확인해 주세요."
        )
    if measured("mcp_width", "proximal_width") and f.mcp_width < f.proximal_width:
        out.append("MCP 폭(D14)이 근위지골 폭(D02)보다 작습니다. 측정 위치를 확인해 주세요.")

    # 5) 관절이 몸통보다 가늘게 나오면 측정 위치 실수일 가능성
    if exceeds("proximal_width", "pip_width", 1.0) or exceeds("proximal_height", "pip_height", 1.0):
        out.append("PIP 관절(D06·D07)이 근위지골 중간(D02·D03)보다 가늘게 측정됐습니다. 관절의 가장 굵은 곳을 다시 재 주세요.")
    if exceeds("dip_width", "pip_width", 1.0) or exceeds("dip_height", "pip_height", 1.0):
        out.append("건측 DIP(D19·D20)가 환측 PIP(D06·D07)보다 굵게 측정됐습니다. 측정 위치를 확인해 주세요.")

    # 6) 마디 비율 (손가락 해부 비율의 넓은 범위, 벗어나면 측정 실수 의심)
    r1 = f.middle_length / f.contra_proximal_length
    r2 = f.distal_length / f.middle_length
    if measured("middle_length", "contra_proximal_length") and not 0.45 <= r1 <= 0.80:
        out.append(f"중간마디/근위지골 비율 D17/D16 = {r1:.2f} 가 일반 범위(0.45~0.80)를 벗어납니다. 관절 중심점을 다시 확인해 주세요.")
    if measured("distal_length", "middle_length") and not 0.60 <= r2 <= 1.10:
        out.append(f"끝마디/중간마디 비율 D18/D17 = {r2:.2f} 가 일반 범위(0.60~1.10)를 벗어납니다. 관절 중심점을 다시 확인해 주세요.")
    return out


def defaulted_warning(defaulted: tuple[str, ...]) -> str | None:
    """YAML 에 없어서 기본값(실측 아님)을 쓴 치수 안내."""
    if not defaulted:
        return None
    a = [label(n) for n in defaulted if BY_FIELD[n].a_type]
    other = [BY_FIELD[n].code for n in defaulted if not BY_FIELD[n].a_type]
    parts = []
    if a:
        parts.append("A형 계산에 쓰는 " + ", ".join(a))
    if other:
        parts.append("3D·B형용 " + ", ".join(other))
    return "입력 파일에 없어 기본값(실측 아님)을 쓴 치수: " + " / ".join(parts)


def input_warnings(cfg: ATypeConfig) -> list[str]:
    """계산 전에 보여 줄 입력 경고 (기본값 사용 + 측정값 점검). 빠르므로 CLI 가 시작할 때 먼저 출력한다."""
    out = []
    w = defaulted_warning(cfg.defaulted_finger_fields)
    if w:
        out.append(w)
    out.extend(check_measurements(cfg.finger, cfg.defaulted_finger_fields))
    return out


def _self_check() -> None:
    names = [f.name for f in fields(FingerDimensions)]
    if names != [d.field for d in DIMENSIONS]:
        # assert 는 python -O / 최적화 빌드에서 사라지므로 명시적으로 예외
        raise RuntimeError("FingerDimensions 와 measurements.DIMENSIONS 의 항목·순서가 다릅니다")


_self_check()
