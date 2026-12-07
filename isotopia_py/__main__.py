"""Command line: ``python -m isotopia_py [input] [-o outdir] [--plot NUCLIDE]``.

Like ISOTOPIA 2.23 (``isotopia < isotopia.inp > isotopia.out``), the input is read
from standard input when no file is given and the summary goes to standard
output; .act and other files are written to the output directory.

Not in ISOTOPIA 2.23: after every run the figures of isotopia_py.plots are written to the
output directory too, for the run's daughter (the product with the largest activity at end of
irradiation), or for the desired isotope given by an input line ``plot <nuclide>`` (e.g.
``plot Cu64``) or by ``--plot <nuclide>``. Progress and the figures' location go to standard
error, so they show in the terminal when the summary is redirected to a file.
"""
from __future__ import annotations

import argparse
import sys

from .inputdeck import parse_nuclide
from .run import run
from .state import IsotopiaError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="isotopia_py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", nargs="?", help="input file (default: standard input)")
    parser.add_argument("-o", "--outdir", default=".", help="directory for output files")
    parser.add_argument("--plot", metavar="NUCLIDE",
                        help="draw the figures for this desired isotope, e.g. Cu64 or Tc99m "
                             "(as the input line 'plot NUCLIDE'; overrides it)")
    parser.add_argument("--no-plot", action="store_true",
                        help="make no figures (as the input line 'plot none'; overrides it)")
    parser.add_argument("--fortran-defaults", action="store_true",
                        help="use ISOTOPIA 2.23's defaults (its density table, Bethe-Bloch "
                             "stopping power, single hits, no extra output) to reproduce its results")
    args = parser.parse_args(argv)
    if args.input:
        with open(args.input, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    else:
        lines = sys.stdin.read().splitlines()
    if args.plot:
        lines.append(f"plot {args.plot}")      # the last 'plot' line wins
    if args.no_plot:
        lines.append("plot none")
    try:
        st = run(lines, outdir=args.outdir, fortran_defaults=args.fortran_defaults)
    except IsotopiaError as exc:
        sys.stdout.flush()
        print(str(exc))
        return 1
    return _figures(st, args.outdir)


def _figures(st, outdir: str) -> int:
    """The figures of every run, in the output directory: for the input's 'plot' nuclide if
    there is one, else for the run's daughter. A natural target has no single-isotope figures
    and gets a note only; a 'plot' nuclide the run does not make is an error (exit status 1)."""
    if st.plot_off:               # 'plot none': matplotlib is not even loaded
        print("isotopia_py: no figures (plot none)", file=sys.stderr)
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
