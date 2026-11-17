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

    for c in res.candidates:
        write_curves_csv(c, out / f"curves_design{c.rank}.csv")
    write_json(res, out / "result.json")
    write_markdown(res, out / "report.md", images)

    print("")
    print(f"완료 ({res.elapsed_s:.0f}초). 설계안 {len(res.candidates)}개")
    for c in res.candidates:
        ev = c.evaluation
        print(
            f"  {c.rank}안 [{c.mode}, {c.family}] DIP 오차 RMS {ev.rms_error_deg:.2f}° / 최대 {ev.max_abs_error_deg:.2f}°, "
            f"최소 전달각 {ev.min_transmission_deg:.1f}°, 링크 a={c.design.a:.1f} b={c.design.b:.1f} c={c.design.c:.1f} mm"
        )
    for w in res.warnings:
        print(f"  [확인] {w}")
    print(f"보고서: {(out / 'report.md').resolve()}")
    return 0 if res.candidates else 2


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
    pa.set_defaults(func=cmd_a_type)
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
