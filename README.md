# finger-prosthesis-designer

맞춤형 손가락 의수 자동 설계 프로그램 (종합설계, 2026.12 ~ 2027.6).
손가락 치수를 넣으면 링크 설계 → 운동 확인 → (이후) 강도 해석 → 3D 제작 파일까지 자동으로 만드는 것이 목표입니다.

**현재 단계: A형(PIP 구동) 설계 → 강도 → 3D → FEM 까지 창 프로그램과 Windows 실행파일로 동작합니다.**

| 단계 | 상태 |
|---|---|
| 1. 입력 (치수 22곳·굽힘 범위·목표 DIP) | ✅ 창 프로그램 표 / YAML, 측정값 자동 점검 ([치수 정의·측정법](docs/dimensions.md)) |
| 2~3. 설계안 생성·운동학 (프로이덴슈타인) | ✅ A형 |
| 5. 반복 최적화 (SciPy) | ✅ A형, 상위 3안 + 제작 공차 민감도 |
| 4. 정역학 (커플러·핀 힘, PIP 토크, 가상일 검산) + 부품 강도 해석식 | ✅ A형 ([정역학·FEM 문서](docs/statics_fem.md)) |
| 6. FEM (Gmsh + scikit-fem, 프로그램 안) | ✅ 커플러·끝마디, 응력 색 보기, .vtu 저장 |
| 7. 3D 모델·STL·STEP (CadQuery) + 부품 간섭 검사 | ✅ 개념 모델 (바로 출력용 아님) |
| 창 프로그램 (PySide6 + VTK 3D 화면) | ✅ |
| Windows 실행파일 (PyInstaller, 설치 없이 실행) | ✅ GitHub 자동 빌드 → 릴리스 `windows-build` |
| ANSYS 교차검증 | ⏳ 나중에 |
| B형(MCP 구동) | ⏳ |

## 실행파일로 쓰기 (Windows, 설치 없음)

저장소의 Releases → `windows-build` 에서 받습니다.

- `FingerProsthesisDesigner-win64.zip` (권장): 압축을 풀고 `FingerProsthesisDesigner.exe` 실행. `fpd.exe` 는 명령줄용.
- `FingerProsthesisDesigner.exe` (파일 하나): 실행할 때마다 임시 폴더에 풀어서 시작이 느립니다.

창 프로그램 순서: 치수 입력 → **1. 링크 설계** → 설계안 선택 → **2. 3D 모델** (마우스로 돌려 보기, 자세 슬라이더) →
**3. 강도 FEM** (응력 색, 빨강 = 재료 강도) → **결과 저장** (보고서·STL·STEP·FEM).
3D 화면(VTK)은 시작할 때 **별도 프로세스에서 먼저 시험**합니다. 그래픽 드라이버가 OpenGL 3.2 를 못 주는 PC
(가상 머신·원격 데스크톱·오래된 내장 그래픽)는 VTK 가 초기화하다 프로그램을 통째로 죽일 수 있기 때문입니다.
그래픽 카드 OpenGL 3.2 이상 → (드라이버가 없거나 부족하면) 함께 넣은 Mesa 소프트웨어 OpenGL(느리지만 3D 동작) →
그것도 안 되면 정지 그림(matplotlib). Mesa 는 MIT 라이선스 (`_internal/PySide6/MESA_LICENSE.txt`).
결과는 아래 상태 표시줄과 '기록' 탭에 나옵니다 (`--no-3d` 로 3D 를 강제로 끌 수 있음).
문제가 생기면 `%LOCALAPPDATA%\FingerProsthesisDesigner\last_run.log` 를 보내 주세요.
자체 시험: `fpd.exe selftest --out 시험결과` (설계→강도→3D→FEM 을 작게 한 번 돌림, 1분 안팎).

## 소스로 설치 (Windows, Python 3.10 이상)

```bat
cd finger-prosthesis-designer
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"          REM 링크 설계만
pip install -e ".[dev,all]"      REM 3D·FEM·창 프로그램까지
```

## 실행

```bat
REM 1) 입력 템플릿 만들기 → 메모장으로 치수 수정
fpd init-config my_finger.yaml
REM 2) A형 링크 설계 (+ --cad 3D 모델, --fem 강도 FEM)
fpd a-type my_finger.yaml --out results\lee --fem
REM 3) 창 프로그램
fpd gui my_finger.yaml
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
| `strength.json` | 정역학·강도 해석식·FEM 요약 |
| `cad/*.stl`, `cad/assembly.step` | 부품 STL, 조립 STEP (`--cad`) |
| `fem/*.vtu` | FEM 결과 (ParaView 로 열림, ANSYS 비교용) (`--fem`) |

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
  statics/              재료·하중 경우, 자유물체도 힘·토크, 부품 강도 해석식
  cad/                  부품 배치(3층 옆판), CadQuery 부품·조립·간섭·STL/STEP
  fem/                  Gmsh 메쉬, scikit-fem 선형 탄성(P2, 자유물체·관성 경감), 부품별 하중
  pipeline.py           설계 → 강도 → 3D → FEM → 저장 (명령줄·창·자체 시험 공용)
  gui/app.py            창 프로그램 (PySide6, pyvistaqt)
  gui/gl_check.py       3D 화면 사전 시험 (자식 프로세스, 실패 시 정지 그림)
  selftest.py           설치본·실행파일 자체 시험
  plotting.py / report.py / cli.py
packaging/             PyInstaller 설정·진입점·고정 버전 (Windows 실행파일)
tests/                 pytest (교과서 예제·독립 구현·손계산과 대조)
docs/                  팀 설명 문서
```

## 테스트

```bat
REM 전체 (3D·FEM·창 시험 포함 수 분, 해당 패키지가 없으면 그 시험은 건너뜀)
pytest
REM 최적화 전체 실행 제외 (수 초)
pytest -m "not slow"
```

## 실행파일 만들기

GitHub Actions(`.github/workflows/build-windows.yml`)가 Windows 에서 만들고, 만든 exe 로 자체 시험을 돌린 뒤 릴리스에 올립니다.
직접 만들 때 (Windows):

```bat
pip install -r packaging\requirements-build.txt
pip install -e . --no-deps
pyinstaller packaging\fpd.spec          REM dist\FingerProsthesisDesigner\ (폴더)
set FPD_ONEFILE=1 && pyinstaller packaging\fpd.spec   REM exe 하나
```

macOS 빌드는 하지 않습니다. 용량이 큽니다 (압축 전 약 1.5~2 GB: OpenCascade·VTK·Qt·Gmsh 포함).
라이선스 주의: Gmsh 는 GPL 이라 실행파일을 외부에 배포할 때 GPL 조건을 따라야 합니다 (팀 내부·과제 제출용은 문제 없음).
그 대비로 지금부터 경로는 `pathlib`, 설정 템플릿은 코드에 내장, matplotlib 은 그릴 때만 불러오고, 한글·공백 경로를 테스트합니다.
