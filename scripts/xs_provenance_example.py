"""Example: which cross-section data the Tc-99m yield from p + Mo-100 rests on, for two
energy windows, and the fixed comparison sentence.

    python scripts/xs_provenance_example.py [--solver port|matrix|hits]

--solver hits also hits every product inside a window of 2 mass numbers below and 1
above, 1 charge below and 1 above the target (double hitting, daughters.py).
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isotopia_py.daughters import Window
from isotopia_py.run import run
from isotopia_py.xs_provenance import (
    Provenance,
    compare_provenance,
    data_provenance,
    report_provenance,
)


def route(ebeam: float, eback: float, solver: str) -> Provenance:
    """Run the port for p + Mo100 at one energy window and label the Tc-99m data."""
    lines = ["projectile p", "element Mo", "mass 100",
             f"Ebeam {ebeam}", f"Eback {eback}", "Ibeam 0.15"]
    with tempfile.TemporaryDirectory() as outdir, open(Path(outdir) / "isotopia.out", "w") as out:
        st = run(lines, out=out, outdir=outdir)
        window = Window(A_below=2, A_above=1, Z_below=1, Z_above=1) if solver == "hits" else None
        return data_provenance(st, (43, 99, 1), solver, window=window)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solver", default="port", choices=["port", "matrix", "hits"])
    args = parser.parse_args()

    a = route(16.0, 12.0, args.solver)
    b = route(70.0, 50.0, args.solver)
    print(report_provenance(a))
    print(report_provenance(b))
    print("Comparison:", compare_provenance(a, b))


if __name__ == "__main__":
    main()
