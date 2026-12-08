"""One input format for both questions (not in ISOTOPIA 2.23).

An input file answers one of two questions, and which lines it has decides which:

* **Run a target** ("what does this target make?"): the file names the target with
  ``element`` and ``mass``. ``python -m isotopia_py`` runs it (isotopia_py.run) and draws the
  figures, for ``want <isotope>`` if the file has that line, else for the daughter.
* **Search for a target** ("what is the best way to make this isotope?"): the file has
  ``want <isotope>`` and no ``element`` or ``mass``. ``python -m isotopia_py`` then runs the
  optimal-route search (scripts/optimal_route_v4_step_beam.py) over every candidate target
  and beam energy, and ranks the routes.

The keywords a search shares with a run mean the same thing in both (projectile, Ebeam,
thickness, Ibeam, Tirrad, Tcool, fluxtotal, crosspath). ``Ebeam`` takes a range in a search:
``Ebeam 5 30 step 1``. The keywords only a search uses are listed in SEARCH_KEYWORDS, those
it takes from a run in SHARED_KEYWORDS; anything else in a search file is an error that
says why.

This module only reads the file and builds the search's command line; the search itself is
the script, run in its own Python process (its worker processes need it importable by name).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from . import economics
from .constants import PARSYM, nuc
from .inputdeck import NO_PLOT, REPO, parse_nuclide
from .state import IsotopiaError

SCRIPT = REPO / "scripts" / "optimal_route_v4_step_beam.py"

# Keywords that name the desired isotope ('plot' is the older name of 'want')
WANT_KEYWORDS = ("want", "plot")
# Keywords that name the target: with either, the file runs that target
TARGET_KEYWORDS = ("element", "mass")
# Keywords a search takes from a run, with the same meaning
SHARED_KEYWORDS = ("projectile", "ebeam", "thickness", "ibeam", "tirrad", "tcool", "fluxtotal",
                   "crosspath", "region", "wobtain", "wprice")
# Keywords only a search uses, and what each does (shown in error messages)
SEARCH_KEYWORDS = {
    "rank": "what 'best' means: eoc, eoi or rate",
    "exclude": "a file of nuclides that rule out a route",
    "radioactive": "y: also try radioactive targets",
    "steps": "optimise a beam whose energy changes in N steps",
    "seed": "random seed of the step-beam optimiser",
    "jobs": "number of runs at the same time",
}
RANK_CHOICES = {"eoc": "most of the isotope at the end of cooling",
                "eoi": "most of the isotope at the end of irradiation",
                "rate": "fastest production at the start"}
DEFAULT_STEP = 1.0          # MeV, when a search's Ebeam range gives no step


def _words(lines: list[str]) -> list[tuple[str, list[str], str]]:
    """(keyword, values, line) for every line that is not blank or a comment.

    The keyword is lowercased; the values keep their case (file names)."""
    out = []
    for line in lines:
        text = line.split("#", 1)[0].strip() if not line.lstrip().startswith("#") else ""
        if text:
            parts = text.split()
            out.append((parts[0].lower(), parts[1:], line.strip()))
    return out


def _no_plot(values: list[str]) -> bool:
    """'want none' (or no, n, off): no figures, not an isotope."""
    return len(values) == 1 and values[0].lower() in NO_PLOT


def is_search(lines: list[str]) -> bool:
    """True when the input asks for a search: it wants an isotope and names no target."""
    words = _words(lines)
    wants = any(key in WANT_KEYWORDS and not _no_plot(values) for key, values, _ in words)
    return wants and not any(key in TARGET_KEYWORDS for key, _, _ in words)


def _error(line: str, detail: str) -> IsotopiaError:
    return IsotopiaError(f" ISOTOPIA-error: Error in {line}\n              {detail}")


def _number(line: str, word: str) -> float:
    try:
        return float(word.lower().replace("d", "e"))
    except ValueError:
        raise _error(line, f"'{word}' is not a number") from None


def _yes(line: str, values: list[str]) -> bool:
    if not values or values[0].lower()[:1] not in ("y", "n"):
        raise _error(line, "give y or n")
    return values[0].lower().startswith("y")


def _file(value: str, base: Path | None) -> str:
    """A file named in the input: relative names are relative to the input file's folder."""
    path = Path(value)
    if not path.is_absolute() and base is not None and (base / path).exists():
        path = base / path
    return str(path)


def di_argument(name: str) -> str:
    """The desired isotope as the search script names it: Tc99_g, Tc99_m1, Tc99_m2."""
    z, a, state = parse_nuclide(name)
    return f"{nuc(z).strip()}{a}{('_g', '_m1', '_m2')[state]}"


def search_arguments(lines: list[str], outdir: str | None = None,
                     base: Path | None = None) -> list[str]:
    """The search script's command line for a search input file.

    Parameters
    ----------
    lines
        The input file.
    outdir
        Output folder (``-o``); None keeps the script's default, runs/optimal_route/<DI>.
    base
        Folder of the input file, for the file it names (exclude).

    Raises
    ------
    IsotopiaError
        For a keyword a search does not use, or a value it cannot read, with the reason.
    """
    di = None
    projectiles: list[str] = []
    argv: list[str] = []
    energies = None
    no_plot = False
    for key, values, line in _words(lines):
        if key in WANT_KEYWORDS and _no_plot(values):
            no_plot = True                  # want none: no figures of the ranked routes
        elif key in WANT_KEYWORDS:
            if len(values) != 1:
                raise _error(line, "give one isotope, e.g. want Tc99m")
            try:
                di = di_argument(values[0])
            except ValueError as exc:
                raise _error(line, str(exc)) from None
        elif key == "projectile":
            bad = [p for p in values if p.lower() not in PARSYM]
            if not values or bad:
                raise _error(line, "projectiles are g n p d t h a; a search can try several,"
                                   " e.g. projectile p d")
            projectiles += [p.lower() for p in values]
        elif key == "ebeam":
            nums = [v for v in values if v.lower() != "step"]
            if not 1 <= len(nums) <= 3 or ("step" in (v.lower() for v in values) and len(nums) != 3):
                raise _error(line, "in a search, Ebeam is one energy or a range:"
                                   " Ebeam 16, Ebeam 5 30 or Ebeam 5 30 step 0.5 (MeV)")
            energies = [_number(line, v) for v in nums]
        elif key in ("thickness", "ibeam", "fluxtotal", "steps", "seed", "jobs"):
            if len(values) != 1:
                raise _error(line, f"{key} takes one number")
            value = _number(line, values[0])
            if key in ("steps", "seed", "jobs"):
                if value != int(value):
                    raise _error(line, f"{key} takes a whole number")
                value = int(value)
            flag = {"fluxtotal": "--flux"}.get(key, f"--{key}")
            argv += [flag, str(value)]
        elif key in ("tirrad", "tcool"):
            if not values:
                raise _error(line, f"{key} needs a time, e.g. {key} 1 d")
            argv += [f"--{key}", " ".join(values)]
        elif key == "crosspath":
            if _yes(line, values):
                argv.append("--crosspath")
        elif key == "radioactive":
            if _yes(line, values):
                argv.append("--include-radioactive")
        elif key == "rank":
            if len(values) != 1 or values[0].lower() not in RANK_CHOICES:
                raise _error(line, "rank is one of: " + "; ".join(
                    f"{k} = {v}" for k, v in RANK_CHOICES.items()))
            argv += ["--metric", values[0].lower()]
        elif key == "exclude":
            if len(values) != 1:
                raise _error(line, "exclude takes one file name")
            argv += ["--exclude", _file(values[0], base)]
        elif key == "region":
            if len(values) != 1 or values[0].lower() not in economics.REGIONS:
                raise _error(line, "region is one of: " + "; ".join(
                    f"{k} = {v}" for k, v in economics.REGION_NAMES.items()))
            argv += ["--region", values[0].lower()]
        elif key in ("wobtain", "wprice"):
            if len(values) != 1:
                raise _error(line, f"{key} takes one number")
            value = _number(line, values[0])
            if not 0.0 <= value <= 1.0:
                raise _error(line, f"{key} is a weight from 0 to 1")
            argv += ["--w-obtain" if key == "wobtain" else "--w-price", str(value)]
        else:
            raise _error(line, f"'{key}' is not used in a search, which sets it for every"
                               " candidate target itself. A search uses: want, "
                               + ", ".join(SHARED_KEYWORDS) + ", " + ", ".join(SEARCH_KEYWORDS)
                               + ". To run one target, give element and mass.")
    if di is None:
        raise IsotopiaError(" ISOTOPIA-error: a search needs the isotope you want, e.g. want Tc99m")
    if not projectiles:
        raise IsotopiaError(" ISOTOPIA-error: a search needs the projectile(s) to try,"
                            " e.g. projectile p (or projectile p d a)")
    if energies is not None:
        if len(energies) == 1:            # one energy: every target at that energy
            e = energies[0]
            energies = [e, e + 0.001, DEFAULT_STEP]
        elif len(energies) == 2:
            energies.append(DEFAULT_STEP)
        emin, emax, de = energies
        argv = ["--emin", repr(emin), "--emax", repr(emax), "--de", repr(de)] + argv
    else:
        argv = ["--de", repr(DEFAULT_STEP)] + argv
    argv = [di, "--projectile", *dict.fromkeys(projectiles)] + argv
    if no_plot:
        argv.append("--no-plot")
    if outdir is not None:
        argv += ["--out", str(outdir)]
    return argv


def search(lines: list[str], outdir: str | None = None, base: Path | None = None) -> int:
    """Run the optimal-route search for a search input file; returns its exit status."""
    argv = search_arguments(lines, outdir, base)
    shown = " ".join(f'"{a}"' if " " in a else a for a in argv)
    print(f"isotopia_py: searching for the best route: {SCRIPT.relative_to(REPO).as_posix()} {shown}",
          file=sys.stderr, flush=True)
    sys.stdout.flush()
    return subprocess.run([sys.executable, str(SCRIPT), *argv]).returncode
