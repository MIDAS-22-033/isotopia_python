"""One input format for a run and a search (isotopia_py.searchinput; not in ISOTOPIA 2.23).

1. Which question a file asks: a target (element, mass) means a run; 'want' without a target
   means a search.
2. A search file becomes the search script's command line, which the script accepts.
3. Lines that belong to the other kind of file stop it with a message that says why.
4. The command line sends a search file to the search (the script itself is not run here).

None of these tests needs isotopia.libs/.
"""
from __future__ import annotations

import importlib.util
import io
import sys
from pathlib import Path

import pytest

from isotopia_py import __main__ as cli
from isotopia_py import searchinput as search_mod
from isotopia_py.inputdeck import parse_nuclide
from isotopia_py.run import run
from isotopia_py.searchinput import di_argument, is_search, search_arguments
from isotopia_py.state import IsotopiaError

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "optimal_route", ROOT / "scripts" / "optimal_route_v4_step_beam.py")
opt = importlib.util.module_from_spec(_spec)
sys.modules.setdefault("optimal_route", opt)
_spec.loader.exec_module(opt)

RUN = ["projectile p", "element Mo", "mass 100", "Ebeam 16", "Eback 12", "want Tc99m"]
SEARCH = ["# best way to make Tc-99m", "want Tc99m", "projectile p d", "Ebeam 8 24 step 2",
          "thickness 0.05", "Ibeam 0.1", "Tirrad 1 d 6 h", "Tcool 6 h", "rank eoi", "jobs 4"]


# ---------------------------------------------------------------- which question

@pytest.mark.parametrize("lines, expected", [
    (RUN, False),
    (SEARCH, True),
    (["WANT Tc99m", "Projectile p"], True),                      # any case
    (["plot Tc99m", "projectile p"], True),                      # the older keyword
    (["want Tc99m", "projectile p", "element Mo"], False),       # a target means a run
    (["want Tc99m", "projectile p", "mass 100"], False),
    (["projectile p", "Ebeam 16"], False),                       # nothing wanted: a run
    (["# want Tc99m", "projectile p"], False),                   # a comment is not a line
    (["want none", "projectile p"], False),                      # 'want none' wants no isotope
    (["want Tc99m", "want none", "projectile p"], True),
])
def test_which_question(lines, expected):
    assert is_search(lines) is expected


# ---------------------------------------------------------------- search command line

def test_search_arguments():
    assert search_arguments(SEARCH, outdir="out") == [
        "Tc99_m1", "--projectile", "p", "d", "--emin", "8.0", "--emax", "24.0", "--de", "2.0",
        "--thickness", "0.05", "--ibeam", "0.1", "--tirrad", "1 d 6 h", "--tcool", "6 h",
        "--metric", "eoi", "--jobs", "4", "--out", "out"]


def test_the_script_accepts_the_arguments():
    args = opt.parse_args(search_arguments(SEARCH + ["crosspath y", "radioactive y", "steps 3",
                                                     "seed 7", "fluxtotal 1e13"]))
    assert (args.di, args.projectile, args.emin, args.emax, args.de) == ("Tc99_m1", ["p", "d"], 8, 24, 2)
    assert (args.tirrad, args.metric, args.jobs) == ("1 d 6 h", "eoi", 4)
    assert args.crosspath and args.include_radioactive
    assert (args.steps, args.seed, args.flux) == (3, 7, 1e13)


def test_economic_weights_in_a_search():
    """region, wobtain and wprice mean the same in a search as in a run (--region, --w-obtain,
    --w-price of the script, which replaced its --rarity workbook)."""
    args = opt.parse_args(search_arguments(SEARCH + ["region EU", "wobtain 0.6", "wprice 0.2"]))
    assert (args.region, args.w_obtain, args.w_price) == ("eu", 0.6, 0.2)
    args = opt.parse_args(search_arguments(SEARCH))
    assert (args.region, args.w_obtain, args.w_price) == ("us", 0.0, 0.0)


@pytest.mark.parametrize("ebeam, grid", [
    ("Ebeam 16", [16.0]),                    # one energy: every target at 16 MeV
    ("Ebeam 10 13", [10.0, 11.0, 12.0, 13.0]),    # range, 1 MeV step by default
    ("Ebeam 10 12 0.5", [10.0, 10.5, 11.0, 11.5, 12.0]),
    ("Ebeam 10 12 step 0.5", [10.0, 10.5, 11.0, 11.5, 12.0]),
])
def test_search_energies(ebeam, grid):
    args = opt.parse_args(search_arguments(["want Cu64", "projectile p", ebeam]))
    assert list(opt.energy_grid(args.emin, args.emax, args.de)) == pytest.approx(grid)


def test_search_without_ebeam_keeps_the_script_range():
    args = opt.parse_args(search_arguments(["want Cu64", "projectile p"]))
    assert (args.emin, args.emax, args.de) == (0.001, 200.0, 1.0)


@pytest.mark.parametrize("name, expected", [
    ("Cu64", "Cu64_g"), ("Tc99m", "Tc99_m1"), ("tc99_m1", "Tc99_m1"), ("Sb120n", "Sb120_m2")])
def test_isotope_names_for_the_script(name, expected):
    assert di_argument(name) == expected
    assert opt.parse_nuclide(expected) == parse_nuclide(name)      # the script reads it back


def test_files_are_found_next_to_the_input(tmp_path):
    (tmp_path / "blacklist.txt").write_text("Mo98\n", encoding="utf-8")
    argv = search_arguments(["want Tc99m", "projectile p", "exclude blacklist.txt"], base=tmp_path)
    assert argv[argv.index("--exclude") + 1] == str(tmp_path / "blacklist.txt")


# ---------------------------------------------------------------- mistakes, explained

@pytest.mark.parametrize("lines, message", [
    (["want Tc99m", "projectile p", "Eback 12"], "'eback' is not used in a search"),
    (["want Tc99m", "projectile p", "layer 1 Al 0.01"], "To run one target, give element and mass"),
    (["want Tc99m"], "needs the projectile"),
    (["want Tc99m", "projectile x"], "projectiles are g n p d t h a"),
    (["want Xx99", "projectile p"], "unknown element"),
    (["want Tc99m", "projectile p", "rank best"], "eoc = most of the isotope at the end of cooling"),
    (["want Tc99m", "projectile p", "Ebeam 5 30 step"], "Ebeam 5 30 step 0.5"),
    (["want Tc99m", "projectile p", "jobs 1.5"], "whole number"),
    (["want Tc99m", "projectile p", "radioactive maybe"], "give y or n"),
    (["want Tc99m", "projectile p", "region ru"], "region is one of"),
    (["want Tc99m", "projectile p", "wprice 1.5"], "weight from 0 to 1"),
    (["want Tc99m", "projectile p", "rarity prices.xlsx"], "'rarity' is not used in a search"),
])
def test_search_mistakes(lines, message):
    with pytest.raises(IsotopiaError, match=message):
        search_arguments(lines)


@pytest.mark.parametrize("extra, message", [
    ("rank eoc", "'rank' is for a search for the best target"),
    ("exclude blacklist.txt", "Leave out element and mass to search"),
])
def test_search_keywords_in_a_run(tmp_path, extra, message):
    with pytest.raises(IsotopiaError, match=message):
        run(RUN + [extra], out=io.StringIO(), outdir=str(tmp_path))


def test_energy_range_in_a_run(tmp_path):
    with pytest.raises(IsotopiaError, match="a run takes one beam energy"):
        run(["projectile p", "element Mo", "mass 100", "Ebeam 5 30 step 1"],
            out=io.StringIO(), outdir=str(tmp_path))


def test_no_target_and_nothing_wanted(tmp_path):
    with pytest.raises(IsotopiaError, match="give want <isotope>"):
        run(["projectile p", "Ebeam 16"], out=io.StringIO(), outdir=str(tmp_path))


# ---------------------------------------------------------------- the command line

def test_cli_sends_a_search_to_the_search(tmp_path, monkeypatch):
    seen = {}

    def fake_search(lines, outdir=None, base=None):
        seen.update(lines=lines, outdir=outdir, base=base)
        return 0

    monkeypatch.setattr(cli, "search", fake_search)
    deck = tmp_path / "search.inp"
    deck.write_text("\n".join(SEARCH) + "\n", encoding="utf-8")
    assert cli.main([str(deck), "-o", str(tmp_path / "out")]) == 0
    assert seen["outdir"] == str(tmp_path / "out") and seen["base"] == tmp_path.resolve()


def test_cli_want_option_turns_a_target_free_file_into_a_search(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "search", lambda lines, outdir=None, base=None: seen.setdefault("lines", lines) and 0)
    deck = tmp_path / "search.inp"
    deck.write_text("projectile p\nwant Cu64\n", encoding="utf-8")
    assert cli.main([str(deck), "--want", "Cu67"]) == 0
    assert [ln for ln in seen["lines"] if ln.startswith("want")] == ["want Cu67"]


def test_cli_explains_a_bad_search(tmp_path, capsys):
    deck = tmp_path / "search.inp"
    deck.write_text("want Tc99m\nprojectile p\nEback 12\n", encoding="utf-8")
    assert cli.main([str(deck)]) == 1
    assert "'eback' is not used in a search" in capsys.readouterr().out


def test_search_runs_the_script(monkeypatch):
    calls = []
    monkeypatch.setattr(search_mod.subprocess, "run",
                        lambda cmd: calls.append(cmd) or type("R", (), {"returncode": 0})())
    assert search_mod.search(["want Cu64", "projectile p", "Ebeam 12"], outdir="out") == 0
    cmd = calls[0]
    assert cmd[:2] == [sys.executable, str(search_mod.SCRIPT)]
    assert cmd[2:5] == ["Cu64_g", "--projectile", "p"] and cmd[-2:] == ["--out", "out"]


def test_want_none_in_a_search_skips_the_route_figures():
    argv = search_arguments(["want Tc99m", "projectile p", "want none"])
    assert argv[0] == "Tc99_m1" and "--no-plot" in argv
    assert opt.parse_args(argv).no_plot


def test_cli_no_plot_reaches_the_search(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "search", lambda lines, outdir=None, base=None: seen.setdefault("lines", lines) and 0)
    deck = tmp_path / "search.inp"
    deck.write_text("want Cu64\nprojectile p\n", encoding="utf-8")
    assert cli.main([str(deck), "--no-plot"]) == 0
    assert "--no-plot" in search_arguments(seen["lines"])


def test_cli_want_option_keeps_want_none(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "search", lambda lines, outdir=None, base=None: seen.setdefault("lines", lines) and 0)
    deck = tmp_path / "search.inp"
    deck.write_text("want Cu64\nwant none\nprojectile p\n", encoding="utf-8")
    assert cli.main([str(deck), "--want", "Cu67"]) == 0
    assert [ln for ln in seen["lines"] if ln.startswith("want")] == ["want none", "want Cu67"]
