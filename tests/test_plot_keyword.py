"""The input keyword 'plot' and ``python -m isotopia_py --plot`` (not in ISOTOPIA 2.23).

1. Nuclide names (inputdeck.parse_nuclide), any case, with or without an isomer suffix.
2. The input deck: a bad name and a natural target stop the run before it starts; the
   input echo lists the keyword.
3. The command line writes every figure into the output directory next to the .act files;
   a nuclide the run does not make gives an error and no figures. Needs isotopia.libs/.
"""
from __future__ import annotations

import io

import pytest
from fakes import LIBS

from isotopia_py import plots
from isotopia_py.__main__ import main
from isotopia_py.inputdeck import parse_nuclide
from isotopia_py.run import run
from isotopia_py.state import IsotopiaError

needs_libs = pytest.mark.skipif(not (LIBS / "p" / "Mo100").is_dir(), reason="isotopia.libs not found")
MO100 = ["projectile p", "element Mo", "mass 100", "Ebeam 16.", "Eback 12.", "Ibeam 0.1",
         "Tirrad 6 h", "Tcool 6 h", "hits n"]


@pytest.mark.parametrize("name, expected", [
    ("Cu64", (29, 64, 0)), ("cu64", (29, 64, 0)), ("CU64", (29, 64, 0)), ("Cu64g", (29, 64, 0)),
    ("Tc99m", (43, 99, 1)), ("tc99_m1", (43, 99, 1)), ("Tc99_g", (43, 99, 0)),
    ("Sb120m2", (51, 120, 2)), ("Sb120n", (51, 120, 2)), ("C11", (6, 11, 0)), (" F18 ", (9, 18, 0)),
])
def test_parse_nuclide(name, expected):
    assert parse_nuclide(name) == expected


@pytest.mark.parametrize("name", ["", "Cu", "64Cu", "Xx64", "Cu64x", "Cu-64"])
def test_parse_nuclide_refuses(name):
    with pytest.raises(ValueError):
        parse_nuclide(name)


def test_bad_plot_name_stops_the_run(tmp_path):
    with pytest.raises(IsotopiaError, match="unknown element 'Xx'"):
        run(MO100 + ["plot Xx99"], out=io.StringIO(), outdir=str(tmp_path))


def test_natural_target_with_plot_stops_the_run(tmp_path):
    deck = ["projectile p", "element Mo", "mass 0", "Ebeam 16.", "Eback 12.", "plot Tc99m"]
    with pytest.raises(IsotopiaError, match="single-isotope target"):
        run(deck, out=io.StringIO(), outdir=str(tmp_path))


@needs_libs
def test_cli_writes_the_figures_with_the_outputs(tmp_path, capsys):
    deck = tmp_path / "mo100.inp"
    deck.write_text("\n".join(MO100 + ["plot Tc99m"]) + "\n", encoding="utf-8")
    out = tmp_path / "results"
    out.mkdir()
    assert main([str(deck), "-o", str(out)]) == 0
    for name in plots.FIGURES:
        assert (out / name).stat().st_size > 0, name
    assert (out / "Tc099m.act").is_file()                       # next to the run's own files
    captured = capsys.readouterr()
    assert "desired isotope for the figures" in captured.out    # the input echo
    assert f"figures in {out}" in captured.err
    assert "Figures for Mo-100(p,x)Tc-99m" in (out / "figures_summary.txt").read_text(encoding="utf-8")


@needs_libs
def test_cli_plot_option_for_a_nuclide_not_made(tmp_path, capsys):
    deck = tmp_path / "mo100.inp"
    deck.write_text("\n".join(MO100) + "\n", encoding="utf-8")
    out = tmp_path / "results"
    out.mkdir()
    assert main([str(deck), "-o", str(out), "--plot", "Au198"]) == 1
    assert "Au-198 is not made in this run" in capsys.readouterr().err
    assert not (out / "activity.png").exists()
    assert (out / "Mo099.act").is_file()                        # the run itself is complete


@needs_libs
def test_cli_plots_the_daughter_without_a_plot_line(tmp_path, capsys):
    # No plot line and no --plot: every run gets figures, for the daughter (the product with
    # the largest activity at end of irradiation), and the activities of all products.
    deck = tmp_path / "mo100.inp"
    deck.write_text("\n".join(MO100) + "\n", encoding="utf-8")
    out = tmp_path / "results"
    out.mkdir()
    assert main([str(deck), "-o", str(out)]) == 0
    for name in plots.FIGURES:
        assert (out / name).stat().st_size > 0, name
    summary = (out / "figures_summary.txt").read_text(encoding="utf-8")
    assert "Plotted: Tc-99m, the daughter" in summary
    assert "Products at end of irradiation:" in summary
    assert "figures in" in capsys.readouterr().err


@needs_libs
def test_plot_none_makes_no_figures(tmp_path, capsys):
    deck = tmp_path / "mo100.inp"
    deck.write_text("\n".join(MO100 + ["plot none"]) + "\n", encoding="utf-8")
    out = tmp_path / "results"
    out.mkdir()
    assert main([str(deck), "-o", str(out)]) == 0
    assert not list(out.glob("*.png")) and not list(out.glob("*.gif"))
    assert not (out / "figures_summary.txt").exists()
    assert (out / "Tc099m.act").is_file()                       # the run itself is complete
    assert "no figures (want none)" in capsys.readouterr().err
    st = run(MO100 + ["plot none"], out=io.StringIO(), outdir=str(tmp_path))
    assert st.plot_off and st.plot == ""


@needs_libs
def test_no_plot_flag_overrides_a_plot_line(tmp_path):
    deck = tmp_path / "mo100.inp"
    deck.write_text("\n".join(MO100 + ["plot Tc99m"]) + "\n", encoding="utf-8")
    out = tmp_path / "results"
    out.mkdir()
    assert main([str(deck), "-o", str(out), "--no-plot"]) == 0
    assert not list(out.glob("*.png"))


@needs_libs
def test_repeated_runs_with_memoized_tables_plot_nothing(tmp_path):
    # The second run in one process reuses the memoized cross-section tables and decay library
    # (daughters._xs_table, kinetics._decay_library). Neither the runs nor the caches may load
    # the plots module or write a figure. A fresh process checks that plots is never imported.
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    script = (
        "import io, sys\n"
        "from isotopia_py.run import run\n"
        "deck = " + repr(MO100 + ["plot none"]) + "\n"
        "run(deck, out=io.StringIO(), outdir=sys.argv[1])\n"
        "run(deck, out=io.StringIO(), outdir=sys.argv[1])\n"
        "print('plots loaded:', 'isotopia_py.plots' in sys.modules)\n"
    )
    proc = subprocess.run([sys.executable, "-c", script, str(tmp_path)], cwd=root,
                          capture_output=True, text=True, check=True)
    assert "plots loaded: False" in proc.stdout
    assert not list(tmp_path.glob("*.png")) and not list(tmp_path.glob("*.gif"))
