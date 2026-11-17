"""명령줄 실행.

    fpd init-config [경로]                 입력 YAML 템플릿 만들기
    fpd a-type [설정.yaml] --out 결과폴더   A형 링크 설계 (최적화 → 보고서·그래프)

`python -m fpd ...` 도 같다. 이후 PyInstaller 로 Windows 실행파일(fpd.exe)로 묶는다.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from . import __version__
from .config import ConfigError, default_config, load_config
from .templates import EXAMPLE_A_TYPE_YAML


def _safe_console() -> None:
    """Windows 콘솔(cp949 등)에서 표시 못 하는 글자가 있어도 죽지 않게."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except (ValueError, OSError):
                pass


def cmd_init_config(args) -> int:
    path = Path(args.path)
    if path.exists() and not args.force:
        print(f"이미 있는 파일입니다: {path} (덮어쓰려면 --force)", file=sys.stderr)
        return 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(EXAMPLE_A_TYPE_YAML, encoding="utf-8")
    print(f"설정 템플릿을 만들었습니다: {path.resolve()}")
    return 0


def cmd_a_type(args) -> int:
    # 무거운 모듈(scipy, matplotlib)은 실제로 쓸 때만 import
    from .optimize.type_a import optimize_a_type
    from .report import write_curves_csv, write_json, write_markdown

    if args.config:
        cfg = load_config(args.config)
    else:
        cfg = default_config()
        print("설정 파일을 주지 않아 기본값(임시 치수)으로 계산합니다.")
    opt = cfg.optimizer
    if args.seed is not None:
        opt = dataclasses.replace(opt, seed=args.seed)
    if args.quick:
        opt = dataclasses.replace(opt, maxiter=60, popsize=10, tolerance_samples=60)
    cfg = dataclasses.replace(cfg, optimizer=opt).validate()

    from .measurements import input_warnings

    pre = input_warnings(cfg)
    if pre:
        print("입력 확인 (계산은 계속합니다):")
        for w in pre:
            print(f"  - {w}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"A형 링크 설계 시작 → 결과 폴더: {out.resolve()}")
    res = optimize_a_type(cfg, progress=lambda m: print("  " + m, flush=True))

    images: dict[str, str] = {}
    if not args.no_plots and res.candidates:
        from .plotting import animate_linkage, plot_linkage_poses, plot_summary

        print("  그래프 저장 중...")
        plot_summary(cfg, res.candidates, out / "summary.png")
        images["DIP 곡선 · 오차 · 전달각 · 손끝 궤적"] = "summary.png"
        for c in res.candidates:
            name = f"linkage_design{c.rank}.png"
            plot_linkage_poses(cfg, c, out / name)
            images[f"{c.rank}안 링크 자세"] = name
        if not args.no_anim:
            print("  애니메이션(GIF) 저장 중...")
            animate_linkage(cfg, res.candidates[0], out / "linkage_design1.gif")
            images["1안 애니메이션"] = "linkage_design1.gif"

    bundle = None
    if res.candidates:
        from .pipeline import DesignBundle, run_cad, run_fem, run_strength, save_bundle

        best = res.candidates[0]
        bundle = DesignBundle(cfg, best, run_strength(cfg, best))
        say = lambda m: print("  " + m, flush=True)  # noqa: E731
        try:
            if args.cad or args.fem:
                bundle.cad = run_cad(cfg, best, progress=say)
            if args.fem:
                bundle.fem = run_fem(cfg, best, progress=say)
        except ImportError as e:
            print(f"3D·FEM 에 필요한 패키지가 없습니다 ({e}). pip install -e \".[all]\" 로 설치하세요.", file=sys.stderr)
            return 1
        save_bundle(bundle, out, progress=say)

    for c in res.candidates:
        write_curves_csv(c, out / f"curves_design{c.rank}.csv")
    write_json(res, out / "result.json")
    write_markdown(res, out / "report.md", images, bundle=bundle)

    print("")
    print(f"완료 ({res.elapsed_s:.0f}초). 설계안 {len(res.candidates)}개")
    for c in res.candidates:
        ev = c.evaluation
        print(
            f"  {c.rank}안 [{c.mode}, {c.family}] DIP 오차 RMS {ev.rms_error_deg:.2f}° / 최대 {ev.max_abs_error_deg:.2f}°, "
            f"최소 전달각 {ev.min_transmission_deg:.1f}°, 링크 a={c.design.a:.1f} b={c.design.b:.1f} c={c.design.c:.1f} mm"
        )
    if bundle is not None:
        for r in bundle.strength:
            print(
                f"  강도 {r.load_case.name}: 커플러 {r.max_coupler_force_n:.0f} N, 최소 안전계수 {r.min_safety_factor:.2f} "
                f"({r.critical.part} {r.critical.mode}) {'OK' if r.ok else '부족'}"
            )
        for pf in bundle.fem:
            print(f"  FEM {pf.part} {pf.load_case.key}: 최대 {pf.result.max_von_mises:.1f} MPa, 안전계수 {pf.safety_factor:.2f}")
    for w in res.warnings:
        print(f"  [확인] {w}")
    print(f"보고서: {(out / 'report.md').resolve()}")
    return 0 if res.candidates else 2


def cmd_selftest(args) -> int:
    from .selftest import run_selftest

    return run_selftest(Path(args.out), render=args.render)


def cmd_gui(args) -> int:
    from .gui.app import main as gui_main

    argv = ([args.config] if args.config else []) + (["--no-3d"] if args.no_3d else [])
    return gui_main(argv)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fpd", description="맞춤형 손가락 의수 자동 설계 프로그램")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pi = sub.add_parser("init-config", help="입력 YAML 템플릿 만들기")
    pi.add_argument("path", nargs="?", default="a_type.yaml")
    pi.add_argument("--force", action="store_true", help="이미 있으면 덮어쓰기")
    pi.set_defaults(func=cmd_init_config)

    pa = sub.add_parser("a-type", help="A형(PIP 구동) 링크 설계")
    pa.add_argument("config", nargs="?", help="입력 YAML (생략하면 기본 임시 치수)")
    pa.add_argument("--out", default="results/a_type", help="결과 폴더 (기본 results/a_type)")
    pa.add_argument("--seed", type=int, default=None, help="난수 시드 (결과 재현용)")
    pa.add_argument("--quick", action="store_true", help="빠른 확인용 (탐색 축소, 정확도 낮음)")
    pa.add_argument("--no-plots", action="store_true", help="그래프 생략")
    pa.add_argument("--no-anim", action="store_true", help="GIF 애니메이션 생략")
    pa.add_argument("--cad", action="store_true", help="3D 모델(STL·STEP)과 부품 간섭 검사 (CadQuery 필요)")
    pa.add_argument("--fem", action="store_true", help="커플러·끝마디 FEM (Gmsh·scikit-fem 필요, 수 분 걸림. --cad 포함)")
    pa.set_defaults(func=cmd_a_type)

    ps = sub.add_parser("selftest", help="설치·실행파일 자체 시험 (설계→강도→3D→FEM 을 작게 한 번)")
    ps.add_argument("--out", default="fpd_selftest", help="결과 폴더")
    ps.add_argument("--render", action="store_true", help="3D 화면 그리기(OpenGL)까지 시험")
    ps.set_defaults(func=cmd_selftest)

    pg = sub.add_parser("gui", help="창 프로그램 실행")
    pg.add_argument("config", nargs="?", help="처음에 불러올 입력 YAML (선택)")
    pg.add_argument("--no-3d", action="store_true", help="3D 가속을 쓰지 않고 정지 그림으로 보기 (원격 데스크톱 등)")
    pg.set_defaults(func=cmd_gui)
    return p


def main(argv=None) -> int:
    _safe_console()
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as e:
        print(f"입력 오류: {e}", file=sys.stderr)
        return 1
    except FileNotFoundError as e:
        print(f"파일을 찾을 수 없습니다: {e.filename}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
