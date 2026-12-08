"""Run one ISOTOPIA input and draw its figures (isotopia_py.plots).

    python scripts/plot_route.py inputs/cu64_optimal.inp Cu64
    python scripts/plot_route.py deck.inp Tc99_m1 --out runs/plots/tc99m --tmax 5d

Writes into --out (default runs/plots/<input name>):
    isotopia.out, the .act files ...   the ISOTOPIA run itself
    mass_vs_irradiation_time.png       DI grams during a long irradiation, net production rate
    activity.png                       activity of the DI, main contributors and total
    layers.png                         the stack along the beam (layers and target)
    decay_tree.png                     reactions and decay chains from target to DI and beyond
    decay_tree_scaled.png              the same, boxes sized by the atoms of each nuclide at end of irradiation
    decay_tree.gif                     animated, 5 frames from early irradiation to end of cooling, with the DI mass below
    figures_summary.txt               optimal irradiation time and the numbers behind the figures

The DI is named as for the input keyword 'plot' (inputdeck.parse_nuclide): Cu64 (ground
state), Tc99m or Tc99_m1 (first isomer). --tmax sets the longest irradiation of the mass
scan, e.g. 120h, 10d, 2y (default: 10 DI half-lives). Needs files/ and isotopia.libs/ in
this repository, as for isotopia_py.run.

The same figures are made by `python -m isotopia_py deck.inp -o outdir` when the input has
a line `plot <nuclide>` (or with --plot <nuclide>); this script adds --tmax.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isotopia_py import plots  # noqa: E402
from isotopia_py.inputdeck import parse_nuclide as _parse_nuclide  # noqa: E402
from isotopia_py.run import run  # noqa: E402

_UNIT = {"s": 1.0, "m": 60.0, "h": plots.HOUR, "d": plots.DAY, "y": plots.YEAR}


def parse_nuclide(name: str):
    try:
        return _parse_nuclide(name)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


def parse_time(text: str) -> float:
    m = re.fullmatch(r"\s*([0-9.eE+-]+)\s*([smhdy])\s*", text)
    if not m:
        raise SystemExit(f"cannot parse time '{text}' (e.g. 120h, 10d, 2y)")
    return float(m.group(1)) * _UNIT[m.group(2)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", help="ISOTOPIA input file")
    ap.add_argument("di", help="desired isotope, e.g. Cu64 or Tc99_m1")
    ap.add_argument("--out", default=None, help="output directory (default runs/plots/<input name>)")
    ap.add_argument("--tmax", default=None, help="longest irradiation of the mass scan, e.g. 10d")
    args = ap.parse_args(argv)
    di = parse_nuclide(args.di)
    out = Path(args.out or ROOT / "runs" / "plots" / Path(args.input).stem)
    out.mkdir(parents=True, exist_ok=True)
    lines = Path(args.input).read_text(encoding="utf-8").splitlines()
    with open(out / "isotopia.out", "w", encoding="utf-8", newline="\n") as fh:
        st = run(lines, out=fh, outdir=str(out))
    summary = plots.make_figures(st, di, str(out),
                                 t_max=parse_time(args.tmax) if args.tmax else None)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # β, α on a Windows console
    except (AttributeError, ValueError):
        pass
    print(summary)
    print(f"figures in {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
