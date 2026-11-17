# finger-prosthesis-designer

맞춤형 손가락 의수 자동 설계 프로그램 (종합설계, 2026.12 ~ 2027.6).
손가락 치수를 넣으면 링크 설계 → 운동 확인 → (이후) 강도 해석 → 3D 제작 파일까지 자동으로 만드는 것이 목표입니다.

**현재 단계: A형(PIP 구동) 4절 링크 운동학 + 링크 설계 최적화.** GUI 없이 명령줄로 동작합니다.

| 단계 | 상태 |
|---|---|
| 1. 입력 (치수 22곳·굽힘 범위·목표 DIP) | ✅ YAML 입력, 측정값 자동 점검 ([치수 정의·측정법](docs/dimensions.md)) |
| 2~3. 설계안 생성·운동학 (프로이덴슈타인) | ✅ A형 |
| 5. 반복 최적화 (SciPy) | ✅ A형, 상위 3안 + 제작 공차 민감도 |
| 4·6. 파지력·구조 (정역학, FEM) | ⏳ 다음 |
| 7. 3D 모델·STL (CadQuery) | ⏳ |
| GUI (PyQt) + Windows 실행파일 (PyInstaller) | ⏳ |
| B형(MCP 구동) | ⏳ |

## 설치 (Windows, Python 3.10 이상)

```bat
cd finger-prosthesis-designer
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

## 실행

```bat
REM 1) 입력 템플릿 만들기 → 메모장으로 치수 수정
fpd init-config my_finger.yaml
REM 2) A형 링크 설계
fpd a-type my_finger.yaml --out results\lee
```

`python -m fpd a-type ...` 도 같습니다. 기본 설정으로 1분 안팎 걸립니다 (`--quick` 은 빠른 확인용).

결과 폴더:

| 파일 | 내용 |
|---|---|
| `report.md` | 추천 3안 비교표, 경고, 그래프 (한국어) |
| `summary.png` | DIP–PIP 곡선, 오차, 전달각, 손끝 궤적 |
| `linkage_designN.png`, `linkage_design1.gif` | 링크 자세·애니메이션 |
| `curves_designN.csv` | PIP 별 DIP·오차·전달각·손끝 좌표 (ANSYS/CAD 교차검증용, 엑셀에서 열림) |
| `result.json` | 전체 결과 (다음 단계 프로그램 입력용) |

## 단위·부호

길이 mm, 힘 N, 각도 deg(입출력) / rad(내부). 측면에서 본 2D, +x 손끝 방향, +y 손등 방향, **굽힘이 +**.
자세한 좌표계·유도·가정은 [docs/a_type_kinematics.md](docs/a_type_kinematics.md).

## 구조

```
src/fpd/
  config.py            입력 (치수 22곳, 운동 범위, 목표, 제약, 최적화 설정) + 검증
  measurements.py      치수 목록(D01~D22)·측정값 자동 점검
  targets.py           목표 DIP 곡선 (2/3 비율 또는 반대손 측정표)
  geometry.py          2D 기하 유틸
  kinematics/fourbar.py   일반 4절 링크 (프로이덴슈타인, 전달각, 속도비, 그라쇼프)
  kinematics/type_a.py    A형 매핑 (PIP→DIP, 손끝 궤적, 간섭·외곽 검사)
  optimize/type_a.py      차분진화 → Nelder-Mead, 설계군 4개, 상위 3안, 공차 몬테카를로
  plotting.py / report.py / cli.py
tests/                 pytest (교과서 예제·독립 구현·손계산과 대조)
docs/                  팀 설명 문서
```

## 테스트

```bat
REM 전체 (약 1분)
pytest
REM 최적화 전체 실행 제외 (수 초)
pytest -m "not slow"
```

## 실행파일 계획

GUI 단계에서 PyInstaller 로 Windows 용 단일 실행파일(`fpd.exe`)을 만듭니다 (macOS 빌드는 하지 않음).
그 대비로 지금부터 경로는 `pathlib`, 설정 템플릿은 코드에 내장, matplotlib 은 그릴 때만 불러오고, 한글·공백 경로를 테스트합니다.
