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

The DI is named like the optimal-route script: Cu64 (ground state), Tc99_m1 (isomer).
--tmax sets the longest irradiation of the mass scan, e.g. 120h, 10d, 2y (default: 10
DI half-lives). Needs files/ and isotopia.libs/ in this repository, as for isotopia_py.run.
"""
from __future__ import annotations

import argparse
import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isotopia_py import plots  # noqa: E402
from isotopia_py.constants import NUC  # noqa: E402
from isotopia_py.run import run  # noqa: E402

_NAME = re.compile(r"^([A-Z][a-z]?)(\d{1,3})(?:_(g|m1|m2))?$")
_UNIT = {"s": 1.0, "m": 60.0, "h": plots.HOUR, "d": plots.DAY, "y": plots.YEAR}


def parse_nuclide(name: str):
    m = _NAME.match(name.strip())
    if not m:
        raise SystemExit(f"cannot parse nuclide '{name}' (expected e.g. Cu64, Tc99_m1)")
    symbol, mass, state = m.groups()
    symbols = [s.strip() for s in NUC]
    if symbol not in symbols:
        raise SystemExit(f"unknown element '{symbol}'")
    return symbols.index(symbol) + 1, int(mass), {None: 0, "g": 0, "m1": 1, "m2": 2}[state]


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
    net = plots.network(st)
    mass = plots.plot_mass_vs_irradiation_time(st, di, str(out / "mass_vs_irradiation_time.png"),
                                               t_max=parse_time(args.tmax) if args.tmax else None,
                                               net=net)
    act = plots.plot_activity(st, di, str(out / "activity.png"), net=net)
    stack = plots.plot_layers(st, str(out / "layers.png"))
    tree = plots.plot_decay_tree(st, di, str(out / "decay_tree.png"), net=net)
    plots.plot_decay_tree(st, di, str(out / "decay_tree_scaled.png"), net=net, at_time=float(st.Tir))
    plots.animate_decay_tree(st, di, str(out / "decay_tree.gif"), net=net)

    d = plots._duration
    summary = io.StringIO()
    w = summary.write
    w(f"Figures for {plots._route(st, di)}  ({'double hitting' if st.flaghits else 'single hit'})\n\n")
    w(f"Optimal irradiation time: {mass['verdict']}\n")
    w(f"  DI half-life {d(mass['half_life']) if mass['half_life'] is not None else 'unknown'}; "
      f"largest mass in the scan {mass['m_peak']:.4e} g; scan up to {d(mass['times'][-1])}\n")
    w(f"  at the run's Tirrad ({d(mass['t_run'])}): {mass['m_run']:.4e} g\n\n")
    w(f"Activity at end of irradiation: total {act['eoi_total_Bq']:.4e} Bq, "
      f"{plots._name(di)} {act['eoi_di_Bq']:.4e} Bq\n")
    w("  largest other contributors: " + ", ".join(plots._name(n) for n in act["top"]) + "\n\n")
    w("Stack along the beam:\n")
    for s in stack:
        what = "TARGET " if s["target"] else f"layer {s['number']} "
        energies = ("not reached" if not s["reached"] else
                    f"{s['E_in']:.4g} MeV in, beam stops at {s['reach']:.4g} cm" if s["E_out"] == 0
                    else f"{s['E_in']:.4g} -> {s['E_out']:.4g} MeV")
        w(f"  {what}{s['name']:8s} {s['cm']:.4g} cm   {energies}\n")
    w("\nDecay tree edges (from -> to: kind, value):\n")
    for a, b, kind, value, text in sorted(tree["edges"], key=lambda e: (tree["depth"][e[0]], e[0], e[1])):
        val = f"{value:.3e} /s" if kind == "beam" else f"{value * 100:.4g} %"
        w(f"  {plots._name(a):9s} -> {plots._name(b):9s} {kind:5s} {text:10s} {val}\n")
    hot = sorted(((n, s) for n, s in tree["hazard"].items() if plots._hot(s)), key=lambda x: -x[1])
    w("\nTotal hazard High or above on the tree (radiological + chemical, 0-10):\n")
    for n, s in hot:
        kind = "radioactive" if tree["radioactive"].get(n) else "stable (chemical)"
        w(f"  {plots._name(n):9s} {s:.2f}  {plots._hot(s)[0]:10s} {kind}\n")
    if not hot:
        w("  none\n")
    (out / "figures_summary.txt").write_text(summary.getvalue(), encoding="utf-8")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # β, α on a Windows console
    except (AttributeError, ValueError):
        pass
    print(summary.getvalue())
    print(f"figures in {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
