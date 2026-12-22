"""명령줄 실행.

    fpd init-config [경로]                 입력 YAML 템플릿 만들기
    fpd a-type [설정.yaml] --out 결과폴더   A형 링크 설계 (최적화 → 보고서·그래프)
    fpd baseline [설정.yaml] --save 기준.json / --ref 기준.json   코드 변경 전후 결과 비교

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


def cmd_baseline(args) -> int:
    from . import baseline as B

    if not args.save and not args.ref:
        print("--save(기준 만들기) 또는 --ref(기준과 비교) 중 하나는 있어야 합니다", file=sys.stderr)
        return 2

    def say(m):
        print(f"  {m}", flush=True)

    try:
        ref = B.load_baseline(Path(args.ref)) if args.ref else None
    except ValueError as e:  # JSON 문법 오류·형식 다름
        print(f"기준 파일을 읽을 수 없습니다: {e}", file=sys.stderr)
        return 2
    if args.config:
        cfg, source = load_config(args.config), str(args.config)
    elif ref is not None:
        cfg, source = B.baseline_config(ref), ref.get("source_config", "")
    else:
        cfg, source = default_config(), "(기본값)"
        print("설정 파일을 주지 않아 기본값(임시 치수)으로 계산합니다.")

    if ref is not None and not args.redesign:
        design, opt_mode = B.design_from_dict(ref["design"]), ref.get("optimizer", "")
        print(f"기준 파일의 설계안(링크 치수)을 그대로 씁니다: {args.ref}")
    else:
        from .pipeline import quick_config, run_design

        opt_mode = "quick" if (args.quick or (ref is not None and ref.get("optimizer") == "quick")) else "full"
        print(f"링크 설계(최적화) 중... ({'빠르게' if opt_mode == 'quick' else '기본 설정'})", flush=True)
        res = run_design(quick_config(cfg) if opt_mode == "quick" else cfg)
        if not res.candidates:
            print("제약을 만족하는 설계안이 없습니다", file=sys.stderr)
            return 2
        design = res.candidates[0].design

    fem = args.fem or bool(ref and ref["settings"].get("fem"))
    mesh = tuple(ref["settings"]["fem_mesh_mm"]) if ref else B.FEM_MESH_COARSE
    try:
        values = B.measure(cfg, design, fem=fem, fem_mesh=mesh, progress=say)
    except ImportError as e:
        print(f"FEM 에 필요한 패키지가 없습니다 ({e}). pip install -e \".[all]\" 후 다시 실행하세요.", file=sys.stderr)
        return 2

    changed = 0
    if ref is not None:
        notes = [f"입력이 기준과 다름: {d}" for d in B.input_differences(ref, cfg, include_optimizer=args.redesign)]
        if args.redesign:
            notes.append("--redesign: 최적화부터 다시 돌렸으므로 설계안이 바뀌면 그 뒤 값도 모두 바뀝니다")
        rows = B.compare(ref["values"], values)
        changed = sum(r.status != "같음" for r in rows)
        print()
        for n in notes:
            print(f"[주의] {n}")
        for line in B.format_rows(rows, show_all=args.all):
            print(line)
        print(f"\n결과: 항목 {len(rows)}개 중 {changed}개 바뀜 (허용 차이: 계산 0.01%, FEM 2%)")
        if args.report:
            rp = Path(args.report)
            rp.parent.mkdir(parents=True, exist_ok=True)
            rp.write_text(B.markdown_report(rows, ref, args.ref, notes), encoding="utf-8")
            print(f"비교표: {rp.resolve()}")
    if args.save:
        data = B.make_baseline(cfg, design, values, fem, mesh, source=source, optimizer=opt_mode)
        print(f"기준 파일 저장: {B.save_baseline(Path(args.save), data).resolve()} (항목 {len(values)}개)")
        return 0
    return 1 if changed else 0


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
    pa.add_argument("--fem", action="store_true", help="부품 4개(커플러·끝마디·근위 링·중간 소켓) FEM (Gmsh·scikit-fem 필요, 수 분 걸림. --cad 포함)")
    pa.set_defaults(func=cmd_a_type)

    ps = sub.add_parser("selftest", help="설치·실행파일 자체 시험 (설계→강도→3D→FEM 을 작게 한 번)")
    ps.add_argument("--out", default="fpd_selftest", help="결과 폴더")
    ps.add_argument("--render", action="store_true", help="3D 화면 그리기(OpenGL)까지 시험")
    ps.set_defaults(func=cmd_selftest)

    pb = sub.add_parser(
        "baseline", help="기준값 저장·비교 (같은 치수·하중으로 코드 변경 전후 결과가 바뀌었는지 확인)",
        description="바꾸기 전: fpd baseline 설정.yaml --save 기준.json --fem / 바꾼 뒤: fpd baseline --ref 기준.json",
    )
    pb.add_argument("config", nargs="?", help="입력 YAML (--ref 만 주면 기준 파일 안의 입력을 그대로 씀)")
    pb.add_argument("--save", metavar="JSON", help="지금 결과를 기준 파일로 저장 (--ref 와 같이 주면 비교 후 갱신)")
    pb.add_argument("--ref", metavar="JSON", help="기준 파일과 비교 (바뀐 항목이 있으면 종료 코드 1)")
    pb.add_argument("--fem", action="store_true", help="FEM 최대 응력도 기록 (거친 메쉬, 3분 안팎)")
    pb.add_argument("--quick", action="store_true", help="설계안을 새로 만들 때 빠른 최적화 사용")
    pb.add_argument("--redesign", action="store_true", help="기준의 설계안 대신 최적화부터 다시 돌려 비교")
    pb.add_argument("--report", metavar="MD", help="비교표를 마크다운 파일로 저장")
    pb.add_argument("--all", action="store_true", help="바뀌지 않은 항목도 모두 출력")
    pb.set_defaults(func=cmd_baseline)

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
