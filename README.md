# finger-prosthesis-designer

An automatic designer for a **custom four-bar-linkage finger prosthesis**. Give it a set of hand measurements and it produces a linkage design, a statics/strength check, a 3D model (STL/STEP), and an in-app FEM stress analysis — packaged as a PySide6 desktop application and a Windows executable.

Capstone design project, Mechanical Engineering, Tech University of Korea (2026.12 – 2027.6).
The current scope is **type A**: amputation between fingertip and middle phalanx with the PIP joint preserved; the four-bar linkage drives the DIP joint from the remaining proximal joint.

## What it does

| Stage | Result |
|---|---|
| Input | 22 hand/finger measurements (D01–D22) from a table or YAML, with automatic plausibility checks and a measurement guide |
| Kinematics | Freudenstein closed-form four-bar position and velocity, transmission angle, fingertip trajectory, self-interference and protrusion checks |
| Optimization | Differential evolution → Nelder–Mead over 4 linkage families: top 3 designs plus a Monte Carlo sensitivity study of manufacturing tolerances |
| Statics | Free-body diagram of the fingertip load → coupler and pin forces, required user PIP torque, analytic strength checks (bearing, tear-out, pin shear, Euler buckling, root bending) for PLA, PA12 and SUS304, cross-checked by the principle of virtual work |
| FEM (in-app) | Gmsh tetrahedral mesh → scikit-fem quadratic linear elasticity with cosine pin-bearing loads, free-body loading (inertia relief + 3-2-1 constraints) and multigrid-preconditioned CG; coupler, distal segment, proximal ring and middle socket; stress contours in the GUI and `.vtu` export for ParaView |
| 3D model | CadQuery parametric parts (proximal ring, middle socket, distal segment, coupler, pins), three-layer side-plate layout, per-pose assembly, boolean interference check, STL/STEP export |
| Desktop app | PySide6 + VTK: measurements → design → interactive 3D with a PIP slider → FEM stress colours → save the report, STL, STEP and FEM results |
| Windows build | PyInstaller one-folder and one-file builds, built and self-tested by GitHub Actions and published to the `windows-build` release |

**Tech:** Python 3.12 · SciPy · NumPy · CadQuery/OCCT · Gmsh · scikit-fem · pyamg · PySide6 · pyvista/VTK · PyInstaller · pytest · GitHub Actions

Before the main window uses VTK, a child process probes the 3D path; on machines without an OpenGL 3.2 driver the application switches to a bundled Mesa software renderer (llvmpipe, MIT) or to a static preview instead of crashing.

## Status and limitations

- The 3D parts are for **trial prints, not for wearing**: finger sizes are defaults, pin fits are assumed values (print `fit_coupon` first), press-fit holding force is untested, and supports are not included.
- With the example dimensions, no parts overlap over PIP 0–100° (checked every 2.5°).
- FEM uses a linear isotropic material and does not model FDM layer-to-layer strength; the **proximal ring and middle socket do not reach the target safety factor of 2** with the default or reinforced dimensions, and the computed pressure on the residual finger is several MPa ([details](docs/statics_fem.md)).
- ANSYS cross-validation is still to do, and type B (MCP-driven) is planned.
- Gmsh is **GPL**, so redistributing the executable has to follow GPL terms; Mesa is MIT.

## Quick start

Windows, nothing to install: Releases → `windows-build` → unzip `FingerProsthesisDesigner-win64.zip` → run `FingerProsthesisDesigner.exe`.

From source (Python 3.12, 64-bit):

```bat
git clone https://github.com/jiwon140216/finger-prosthesis-designer.git
cd finger-prosthesis-designer
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r packaging\requirements-build.txt
.venv\Scripts\python -m pip install -e . --no-deps
.venv\Scripts\python -m fpd gui configs\example_a_type.yaml
```

More detail, in Korean, follows below: source setup and troubleshooting, command-line use, tests, before/after baseline comparison, and building the executable. Design documentation: [kinematics](docs/a_type_kinematics.md) · [dimensions](docs/dimensions.md) · [statics and FEM](docs/statics_fem.md).

---

맞춤형 손가락 의수 자동 설계 프로그램 (종합설계, 2026.12 ~ 2027.6).
손가락 치수를 넣으면 링크 설계 → 운동 확인 → (이후) 강도 해석 → 3D 제작 파일까지 자동으로 만드는 것이 목표입니다.

**현재 단계: A형(PIP 구동) 설계 → 강도 → 3D → FEM 까지 창 프로그램과 Windows 실행파일로 동작합니다.**

| 단계 | 상태 |
|---|---|
| 1. 입력 (치수 22곳·굽힘 범위·목표 DIP) | ✅ 창 프로그램 표 / YAML, 측정값 자동 점검 ([치수 정의·측정법](docs/dimensions.md)) |
| 2~3. 설계안 생성·운동학 (프로이덴슈타인) | ✅ A형 |
| 5. 반복 최적화 (SciPy) | ✅ A형, 상위 3안 + 제작 공차 민감도 |
| 4. 정역학 (커플러·핀 힘, PIP 토크, 가상일 검산) + 부품 강도 해석식 | ✅ A형 ([정역학·FEM 문서](docs/statics_fem.md)) |
| 6. FEM (Gmsh + scikit-fem, 프로그램 안) | ✅ 커플러·끝마디·근위 링·중간 소켓 (링·소켓은 안전계수 부족), 응력 색 보기, .vtu 저장 |
| 7. 3D 모델·STL·STEP (CadQuery) + 부품 간섭 검사 | ✅ 시험 출력용 (끼워맞춤 값은 가정, `fit_coupon` 으로 먼저 맞출 것) |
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
자체 시험: `fpd.exe selftest --out 시험결과` (설계→강도→3D→FEM 을 작게 한 번 돌림, 2~3분).

## 소스로 실행 (개발·확인용, Windows) — 권장

코드가 바뀔 때마다 exe 를 새로 받을 필요 없이 `git pull` 만 하면 바로 최신 코드로 실행됩니다.
exe 는 큰 단계가 끝날 때만 만듭니다. 아래 순서는 GitHub Windows 서버에서 새 가상환경으로 그대로 돌려 확인합니다
(`.github/workflows/tests.yml` 의 `source-venv`).
아래 명령은 **명령 프롬프트(cmd)와 PowerShell 어디에 붙여 넣어도** 됩니다 (가상환경 활성화 없이 `.venv\Scripts\python` 을 직접 부름,
주석 줄 없음). 붙여 넣은 뒤 마지막 줄이 실행되도록 Enter 를 한 번 더 누르세요.

**0. 준비 (처음 한 번)**

1. Python **3.12 64비트** (python.org → Windows installer (64-bit)). 설치 첫 화면에서 "Add python.exe to PATH" 체크.
   확인: `py -3.12 --version` → `Python 3.12.x`. 3.13 이상은 아직 확인 안 함.
2. Git for Windows (기본값으로 설치). 설치 뒤 cmd 창을 새로 열어야 `git` 이 잡힙니다.
3. 저장소 접근: 공개 저장소면 그대로 받을 수 있고, 비공개로 보인다면 GitHub 계정이 저장소에 초대돼 있어야 합니다 (초대 메일 수락).

**1. 받기 (처음 한 번)** — `git clone` 때 GitHub 로그인 창이 뜨면 "Sign in with your browser" 로 로그인합니다 (저장소가 비공개면 초대받은 계정으로).
경로는 한글·공백·OneDrive 폴더를 피해 `C:\fpd` 를 권장합니다 (가상환경이 약 2 GB).

```bat
mkdir C:\fpd
cd C:\fpd
git clone https://github.com/jiwon140216/finger-prosthesis-designer.git
```

**2. 설치 (처음 한 번, 2~5분)** — 마지막 줄 자체 시험이 `== 결과: 모두 성공 ==` 으로 끝나면 됩니다.

```bat
cd C:\fpd\finger-prosthesis-designer
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r packaging\requirements-build.txt
.venv\Scripts\python -m pip install -e . --no-deps
.venv\Scripts\python -m fpd selftest --out selftest_result
```

**3. 실행 / 다음부터 (업데이트 + 실행)**

```bat
cd C:\fpd\finger-prosthesis-designer
git pull
.venv\Scripts\python -m pip install -r packaging\requirements-build.txt
.venv\Scripts\python -m fpd gui configs\example_a_type.yaml
```

- 가운데 `pip install` 줄은 바뀐 게 없으면 몇 초 만에 끝납니다 (고정 버전 목록이 바뀌었을 때만 실제로 설치).
- 창 프로그램의 기록·오류는 이 명령 창에 나옵니다. 문제가 생기면 명령 창 내용을 복사해 보내 주세요
  (소스 실행은 exe 와 달리 `last_run.log` 를 남기지 않습니다).
- `pip install -e ".[dev,all]"` 도 됩니다 (2026-11 기준 같은 버전이 깔림). 다만 그때그때 최신 버전을 받으므로
  나중에 사람마다 버전이 달라져 결과·동작이 달라질 수 있고, 안 쓰는 PySide6 웹엔진까지 약 400 MB 더 깔립니다.
  팀이 같은 숫자를 보려면 고정 버전 목록을 쓰세요.
- 3D 화면: exe 에는 소프트웨어 OpenGL(Mesa)을 함께 넣었지만 소스 실행에는 없습니다. 그래픽 드라이버가 OpenGL 3.2 를
  못 주는 PC(원격 데스크톱·가상 머신·오래된 내장 그래픽)에서는 3D 대신 정지 그림으로 바뀝니다. 일반 노트북·데스크톱은 3D 동작.
- conda 는 권장하지 않습니다: 확인하지 않았고, conda 와 pip 를 섞으면 Qt·VTK DLL 이 겹쳐 창이 안 뜨는 경우가 흔합니다.
- 링크 설계만 볼 거면 `.venv\Scripts\python -m pip install -e ".[dev]"` (가벼움, 3D·FEM·창 없음).

**흔한 오류**

| 메시지 | 원인 → 대처 |
|---|---|
| `'py'은(는) 내부 또는 외부 명령...` / `No suitable Python runtime found` | Python 3.12 가 없음 → 0-1 다시 (설치 프로그램의 "py launcher" 포함) |
| `'git'은(는) 내부 또는 외부 명령...` | Git 설치 뒤 명령 창을 새로 열지 않음 |
| `Repository not found` / `403` (git clone) | 주소 오타이거나 다른 계정 자격 증명이 저장돼 있음 → Windows '자격 증명 관리자'에서 github.com 항목 지우고 다시 |
| `No matching distribution found` (pip) | 가상환경이 3.12 64비트가 아님 → `.venv` 폴더를 지우고 2단계를 처음부터 |
| `지정된 경로를 찾을 수 없습니다` / `.venv\Scripts\python` 없음 | `cd C:\fpd\finger-prosthesis-designer` 를 안 했거나 2단계 venv 생성 실패 |
| 창에 3D 대신 정지 그림 | 위 '3D 화면' 참고. 창 아래 상태 표시줄의 "3D 화면 사용: …" 문구를 보내 주세요 |

### 변경 전후 비교 (기준값)

같은 치수·하중으로 코드를 바꾸기 전과 후의 숫자를 비교합니다. 저장소에 기준 파일(`tests\golden\example_a_type.json`)이
있으니 보통은 `git pull` 뒤에 비교만 하면 됩니다. 기준 파일의 링크 치수·하중 그대로 다시 계산해 바뀐 항목만 출력하고 비교표를 저장합니다 (FEM 포함 3분 안팎):

```bat
.venv\Scripts\python -m fpd baseline --ref tests\golden\example_a_type.json --report 비교.md
```

내 치수로 기준을 따로 만들려면 바꾸기 전에 `--save`, 바꾼 뒤에 `--ref`:

```bat
.venv\Scripts\python -m fpd baseline my_finger.yaml --save before.json --fem
.venv\Scripts\python -m fpd baseline --ref before.json --report 비교.md
```

- 기준 파일 = 입력 치수·코드 안 하중·재료·설계안(링크 치수) + 핵심 숫자 107개
  (링크 치수, DIP 오차·전달각, 커플러·핀 힘, PIP 토크, 강도식 안전계수 전부, FEM 최대 응력·안전계수).
- 허용 차이: 계산 0.01 %, FEM 2 % (메쉬가 OS 마다 조금 다를 수 있음). 넘으면 '변화' 로 표시, 종료 코드 1.
- 입력이 기준과 다르면 맨 위에 `[주의] 입력이 기준과 다름` 으로 알려 줍니다.
- `--redesign`: 기준의 설계안 대신 최적화부터 다시 돌려 비교 (최적화 코드를 고쳤을 때).
- `pytest` 가 `tests/golden/example_a_type.json` 과 자동으로 비교합니다. 일부러 바꾼 거라면
  `python -m fpd baseline --ref tests\golden\example_a_type.json --save tests\golden\example_a_type.json --fem` 로 갱신 →
  PR 의 JSON 변경분에 어떤 숫자가 얼마나 바뀌었는지 남습니다.

## 실행 (명령줄)

입력 템플릿 만들기 → 메모장으로 치수 수정 → A형 링크 설계(`--cad` 3D 모델, `--fem` 강도 FEM) → 창 프로그램:

```bat
.venv\Scripts\python -m fpd init-config my_finger.yaml
.venv\Scripts\python -m fpd a-type my_finger.yaml --out results\lee --fem
.venv\Scripts\python -m fpd gui my_finger.yaml
```

가상환경을 활성화했다면 `fpd a-type ...` 처럼 줄여 써도 됩니다. 기본 설정으로 1분 안팎 걸립니다 (`--quick` 은 빠른 확인용).

결과 폴더:

| 파일 | 내용 |
|---|---|
| `report.md` | 추천 3안 비교표, 경고, 그래프 (한국어) |
| `summary.png` | DIP–PIP 곡선, 오차, 전달각, 손끝 궤적 |
| `linkage_designN.png`, `linkage_design1.gif` | 링크 자세·애니메이션 |
| `curves_designN.csv` | PIP 별 DIP·오차·전달각·손끝 좌표 (ANSYS/CAD 교차검증용, 엑셀에서 열림) |
| `result.json` | 전체 결과 (다음 단계 프로그램 입력용) |
| `strength.json` | 정역학·강도 해석식·FEM 요약 |
| `cad/*.stl`, `cad/*.step`, `cad/assembly.step` | 부품·끼워맞춤 시편 STL·STEP, 조립 STEP (`--cad`) |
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
  baseline.py           기준값(골든) 저장·비교 (fpd baseline)
  plotting.py / report.py / cli.py
packaging/             PyInstaller 설정·진입점·고정 버전 (Windows 실행파일)
tests/                 pytest (교과서 예제·독립 구현·손계산과 대조, golden/ = 기준값)
docs/                  팀 설명 문서
```

## 테스트

전체 (3D·FEM·창 시험·기준값 비교 포함 수 분, 해당 패키지가 없으면 그 시험은 건너뜀) / 느린 시험 제외 (수십 초):

```bat
.venv\Scripts\python -m pytest
.venv\Scripts\python -m pytest -m "not slow"
```

## 실행파일 만들기

GitHub Actions(`.github/workflows/build-windows.yml`)가 Windows 에서 만들고, 만든 exe 로 자체 시험을 돌린 뒤 릴리스에 올립니다.
직접 만들 때 (Windows, 위 '설치'를 마친 상태에서 명령 프롬프트 cmd). 첫 줄은 폴더형 `dist\FingerProsthesisDesigner\`,
뒤 두 줄은 exe 하나:

```bat
.venv\Scripts\python -m PyInstaller packaging\fpd.spec
set FPD_ONEFILE=1
.venv\Scripts\python -m PyInstaller packaging\fpd.spec
```

용량이 큽니다 (압축 전 약 1.5~2 GB: OpenCascade·VTK·Qt·Gmsh 포함).
라이선스 주의: Gmsh 는 GPL 이라 실행파일을 외부에 배포할 때 GPL 조건을 따라야 합니다 (팀 내부·과제 제출용은 문제 없음).
macOS 빌드는 하지 않습니다. 나중을 대비해 경로는 `pathlib`, 설정 템플릿은 코드에 내장, matplotlib 은 그릴 때만 불러오고, 한글·공백 경로를 테스트합니다.
