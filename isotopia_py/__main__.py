"""Command line: ``python -m isotopia_py [input] [-o outdir] [--want NUCLIDE]``.

One command for both questions; the input file decides which (isotopia_py.searchinput):

* it names a target (``element``, ``mass``): **run** that target and draw the figures;
* it has ``want <isotope>`` and no target: **search** for the best target and beam energy.

For a run, like ISOTOPIA 2.23 (``isotopia < isotopia.inp > isotopia.out``), the input is read
from standard input when no file is given and the summary goes to standard
output; .act and other files are written to the output directory.

Not in ISOTOPIA 2.23: after every run the figures of isotopia_py.plots are written to the
output directory too, for the run's daughter (the product with the largest activity at end of
irradiation), or for the desired isotope given by an input line ``want <nuclide>`` (e.g.
``want Cu64``; ``plot`` is its older name) or by ``--want <nuclide>``. Progress and the
figures' location go to standard error, so they show in the terminal when the summary is
redirected to a file.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .inputdeck import NO_PLOT, parse_nuclide
from .run import run
from .searchinput import is_search, search
from .state import IsotopiaError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="isotopia_py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="?", help="input file (default: standard input)")
    parser.add_argument("-o", "--outdir", default=None,
                        help="directory for output files (default: the current directory for a "
                             "run, runs/optimal_route/<isotope> for a search)")
    parser.add_argument("--want", "--plot", dest="want", metavar="NUCLIDE",
                        help="the isotope you want, e.g. Cu64 or Tc99m (as the input line "
                             "'want NUCLIDE'; overrides it). A run draws its figures for it; an "
                             "input without element and mass searches for the best way to make it")
    parser.add_argument("--no-plot", action="store_true",
                        help="make no figures (as the input line 'want none'; overrides it). "
                             "A search then draws no figures of its ranked routes")
    parser.add_argument("--fortran-defaults", action="store_true",
                        help="use ISOTOPIA 2.23's defaults (its density table, Bethe-Bloch "
                             "stopping power, single hits, no extra output) to reproduce its results")
    args = parser.parse_args(argv)
    if args.input:
        with open(args.input, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    else:
        lines = sys.stdin.read().splitlines()
    if args.want:            # replaces the file's isotope, keeps a 'want none'
        lines = [ln for ln in lines if ln.lower().split()[:1] not in (["want"], ["plot"])
                 or ln.lower().split()[1:2] in [[w] for w in NO_PLOT]]
        lines.append(f"want {args.want}")
    if args.no_plot:
        lines.append("want none")
    try:
        if is_search(lines):
            base = Path(args.input).resolve().parent if args.input else None
            return search(lines, outdir=args.outdir, base=base)
        outdir = args.outdir or "."
        st = run(lines, outdir=outdir, fortran_defaults=args.fortran_defaults)
    except IsotopiaError as exc:
        sys.stdout.flush()
        print(str(exc))
        return 1
    return _figures(st, outdir)


def _figures(st, outdir: str) -> int:
    """The figures of every run, in the output directory: for the input's 'plot' nuclide if
    there is one, else for the run's daughter. A natural target has no single-isotope figures
    and gets a note only; a 'plot' nuclide the run does not make is an error (exit status 1)."""
    if st.plot_off:               # 'plot none': matplotlib is not even loaded
        print("isotopia_py: no figures (want none)", file=sys.stderr)
        return 0
    from . import plots           # matplotlib is loaded only when figures are made
    di = parse_nuclide(st.plot) if st.plot else None
    sys.stdout.flush()
    print("isotopia_py: drawing the figures ...", file=sys.stderr, flush=True)
    try:
        plots.make_figures(st, di, outdir)
    except ValueError as exc:
        if di is None:            # automatic figures: a note, the run itself is complete
            print(f"isotopia_py: no figures: {exc}", file=sys.stderr)
            return 0
        print(f"isotopia_py: figures not made: {exc}", file=sys.stderr)
        return 1
    print(f"isotopia_py: figures in {outdir} (the numbers behind them in figures_summary.txt)",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
