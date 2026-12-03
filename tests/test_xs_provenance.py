"""Tests for xs_provenance.py (data-source labels, no uncertainty values).

The first groups use small made-up library files, so every expected share follows from
the tagging rule by hand. The last group runs p + Mo100 on the real library and derives
its expectations from the library files themselves, so it keeps passing when the
library is updated (skipped without the library, like tests/test_samples.py).
"""
from __future__ import annotations

import tempfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from isotopia_py import xs_provenance as xp
from isotopia_py.daughters import RateGrid, Window
from isotopia_py.decaylib import default_decay_dir
from isotopia_py.inputdeck import data_directories

KEY = (43, 99, 1)            # Tc99m as ISOTOPIA keys it
PARENT = (42, 99, -1)        # Mo99 (total)


# ------------------------------------------------------------------------------------
# Helpers: a fake port State, fake library files and a solver with known answers
# ------------------------------------------------------------------------------------

def write_xs(path: Path, E, xs, dxs=None, library="iaea.2024 + TENDL-2023"):
    """A YANDF-like table with 2 (TENDL) or 3 (IAEA) columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        fh.write(f"# header:\n#   library: {library}\n# datablock:\n")
        for i, e in enumerate(E):
            row = f"{e:.6E} {xs[i]:.6E}" + (f" {dxs[i]:.6E}" if dxs is not None else "")
            fh.write(row + "\n")


def fake_state(tmp_path: Path, E_grid, w):
    """Just the State fields xs_provenance reads, and a grid with R = sum(w * sigma).

    scale = 1e27 cancels the mb -> cm^2 factor.
    """
    (tmp_path / "residual").mkdir(exist_ok=True)
    st = SimpleNamespace(xsfile={}, k0=2, nuclide="Mo100", libname="test",
                         xspath=str(tmp_path) + "/", targetnuclide="Mo100", Ztarget=42,
                         Atarget=100, Ebeam=0.0, Eback=0.0, reaction_rate=defaultdict(float))
    return st, RateGrid(np.asarray(E_grid, float), np.asarray(w, float), 1e27)


def lib(tmp_path, key):
    """Path of the library file the code will look for, for product key (Z, A, is)."""
    z, a, i = key
    ZA = f"{z:03d}{a:03d}" + {0: "g", 1: "m", 2: "n"}.get(i, "")
    return tmp_path / "residual" / f"p-Mo100-rp{ZA}.test"


class LinearSolver:
    """N(t) = sum_c coef_c(t) * R_c: known sensitivities s_c = coef_c R_c / N."""

    def __init__(self, st, coefs: dict, rates: dict):
        self.specs = {xp.target_channel(st, k): k for k in rates}
        self.coefs, self.rates = coefs, rates
        self.times, self.eoi, self.warnings = np.array([0.0, 1.0, 2.0]), 1, []

    def channels(self):
        return list(self.specs)

    def di_atoms(self, scale):
        total = 0.0
        for spec, k in self.specs.items():
            total = total + np.asarray(self.coefs[k]) * self.rates[k] * scale.get(spec, 1.0)
        return total


# ------------------------------------------------------------------------------------
# One channel: share of its rate per data source
# ------------------------------------------------------------------------------------

def test_iaea_file_split_at_end_of_evaluated_range(tmp_path):
    """dxs > 0 up to 20 MeV, 0 above: grid points below 20 MeV are IAEA, the rest extended.

    Constant sigma and equal weights, 5 grid points on each side: 50% / 50%.
    """
    E = np.arange(10.0, 31.0)
    write_xs(lib(tmp_path, KEY), E, np.full(E.size, 100.0), np.where(E <= 20, 5.0, 0.0))
    st, g = fake_state(tmp_path, np.linspace(15.5, 24.5, 10), np.ones(10))
    library, share, _ = xp.channel_source(xp.target_channel(st, KEY), g)
    assert library == "iaea.2024 + TENDL-2023"
    assert share[xp.IAEA] == pytest.approx(0.5) and share[xp.IAEA_EXTENDED] == pytest.approx(0.5)


def test_share_is_weighted_by_the_rate(tmp_path):
    """The share follows w * sigma, not the number of points: sigma 3x larger above 20 MeV."""
    E = np.arange(10.0, 31.0)
    write_xs(lib(tmp_path, KEY), E, np.where(E <= 20, 100.0, 300.0),
             np.where(E <= 20, 5.0, 0.0))
    st, g = fake_state(tmp_path, [15.0, 25.0], [1.0, 1.0])
    _, share, _ = xp.channel_source(xp.target_channel(st, KEY), g)
    assert share[xp.IAEA] == pytest.approx(0.25) and share[xp.IAEA_EXTENDED] == pytest.approx(0.75)


def test_two_column_file_is_tendl(tmp_path):
    E = np.linspace(10, 20, 11)
    write_xs(lib(tmp_path, KEY), E, np.full(11, 100.0), library="tendl.2025")
    st, g = fake_state(tmp_path, [15.0], [1.0])
    library, share, _ = xp.channel_source(xp.target_channel(st, KEY), g)
    assert library == "tendl.2025" and share[xp.TENDL] == 1.0


def test_xsfile_is_user(tmp_path):
    """An 'xsfile' override is labelled user, whatever its columns."""
    E = np.linspace(10, 20, 11)
    user = tmp_path / "Tc99m.loc"
    write_xs(user, E, np.full(11, 100.0), np.full(11, 5.0), library="my measurement")
    st, g = fake_state(tmp_path, [15.0], [1.0])
    st.xsfile[KEY] = str(user)
    _, share, _ = xp.channel_source(xp.target_channel(st, KEY), g)
    assert share[xp.USER] == 1.0


def test_zero_rate_has_no_share(tmp_path):
    """Grid entirely outside the file's range: rate 0, no source credited."""
    E = np.linspace(10, 20, 11)
    write_xs(lib(tmp_path, KEY), E, np.full(11, 100.0), library="tendl.2025")
    st, g = fake_state(tmp_path, [25.0], [1.0])
    _, share, _ = xp.channel_source(xp.target_channel(st, KEY), g)
    assert sum(share.values()) == 0.0


def test_self_check_warns_when_rates_differ(tmp_path):
    """Rebuilt rate is 100 s^-1; a solver rate of 200 means the labels may not match."""
    E = np.linspace(10, 20, 11)
    write_xs(lib(tmp_path, KEY), E, np.full(11, 100.0), library="tendl.2025")
    st, g = fake_state(tmp_path, [15.0], [1.0])
    st.reaction_rate[KEY] = 100.0
    assert xp.channel_source(xp.target_channel(st, KEY), g)[2] == []
    st.reaction_rate[KEY] = 200.0
    assert "labels may not match" in xp.channel_source(xp.target_channel(st, KEY), g)[2][0]


# ------------------------------------------------------------------------------------
# A route: channels weighted by how strongly the DI depends on them
# ------------------------------------------------------------------------------------

def test_route_share_weights_channels_by_sensitivity(tmp_path):
    """DI = 3 R_direct + 1 R_parent: weights 0.75 and 0.25, so IAEA 75%, TENDL 25%."""
    E = np.linspace(10, 20, 11)
    write_xs(lib(tmp_path, KEY), E, np.full(11, 100.0), np.full(11, 5.0))
    write_xs(lib(tmp_path, PARENT), E, np.full(11, 100.0), library="tendl.2025")
    st, g = fake_state(tmp_path, [15.0], [1.0])
    solver = LinearSolver(st, {KEY: [0, 3.0, 3.0], PARENT: [0, 1.0, 1.0]},
                          {KEY: 100.0, PARENT: 100.0})
    p = xp.data_provenance(st, (43, 99, 1), solver, grid=g)
    assert p.share[1][xp.IAEA] == pytest.approx(0.75)
    assert p.share[1][xp.TENDL] == pytest.approx(0.25)
    assert p.main(1) == xp.IAEA
    assert [c.spec.product for c in p.channels] == [(43, 99, 1), (42, 99, 0)]  # by weight
    assert p.libraries == ["iaea.2024 + TENDL-2023", "tendl.2025"]
    assert p.main(0) is None                       # no DI at t = 0: nothing to label


def test_report_has_fixed_descriptions_and_note(tmp_path):
    E = np.linspace(10, 20, 11)
    write_xs(lib(tmp_path, KEY), E, np.full(11, 100.0), library="tendl.2025")
    st, g = fake_state(tmp_path, [15.0], [1.0])
    solver = LinearSolver(st, {KEY: [0, 1.0, 1.0]}, {KEY: 100.0})
    text = xp.report_provenance(xp.data_provenance(st, (43, 99, 1), solver, grid=g))
    assert xp.DESCRIPTION[xp.TENDL] in text and xp.DESCRIPTION[xp.IAEA] not in text
    assert " ".join(xp.RERUN_NOTE.split()) in " ".join(text.split())


def test_channel_source_main():
    c = xp.ChannelSource(None, "x", {xp.IAEA: 0.3, xp.TENDL: 0.7}, np.zeros(1))
    assert c.main == xp.TENDL


# ------------------------------------------------------------------------------------
# Comparison sentences: one fixed sentence per rule
# ------------------------------------------------------------------------------------

def _prov(route: str, main: str | None) -> xp.Provenance:
    """A Provenance whose share at EOI is 100% `main` (or nothing produced)."""
    share = {s: float(s == main) for s in xp.SOURCES}
    return xp.Provenance(route, (43, 99, 1), "test", np.array([0.0, 1.0]), 1, [],
                         [share, share], [])


@pytest.mark.parametrize("ma, mb, expected", [
    (xp.IAEA, xp.IAEA, "Both routes rest mainly on IAEA recommended data"),
    (xp.TENDL, xp.TENDL, "Both routes rest mainly on the same kind of data"),
    (xp.IAEA, xp.TENDL, "may come from the different kinds of data"),
    (None, xp.IAEA, "is not produced by A"),
])
def test_comparison_rules(ma, mb, expected):
    assert expected in xp.compare_provenance(_prov("A", ma), _prov("B", mb))


def test_same_situation_gives_same_sentence():
    """Fixed rules: the sentence depends only on the main sources, not on other details."""
    one = xp.compare_provenance(_prov("A", xp.TENDL), _prov("B", xp.TENDL))
    two = xp.compare_provenance(_prov("C", xp.TENDL), _prov("D", xp.TENDL))
    assert one == two


# ------------------------------------------------------------------------------------
# p + Mo100 -> Tc-99m on the real library; expectations read from the library files
# ------------------------------------------------------------------------------------

# Data folders as the code finds them (same as tests/test_samples.py). The main run
# loads decay data from decaylib.default_decay_dir() since double hitting became the
# default, so that folder is needed too.
ISOTOPIA, LIBS = (Path(d) for d in data_directories())
needs_library = pytest.mark.skipif(
    not ((LIBS / "p" / "Mo100").is_dir() and default_decay_dir().is_dir()),
    reason="needs isotopia.libs/p/Mo100 and the decay data at decaylib.default_decay_dir()")


def _run(ebeam: float, eback: float, hits: bool = True):
    from isotopia_py.run import run
    lines = ["projectile p", "element Mo", "mass 100",
             f"Ebeam {ebeam}", f"Eback {eback}", "Ibeam 0.15"] + ([] if hits else ["hits n"])
    with tempfile.TemporaryDirectory() as outdir, open(Path(outdir) / "out.txt", "w") as out:
        return run(lines, out=out, outdir=outdir)


def _evaluated_range(path: str) -> tuple[float, float] | None:
    """(lowest, highest) energy with dxs > 0 in a library file; None if it has no dxs."""
    _, data = xp.read_xs_file(path)
    if data.shape[1] < 3 or not (data[:, 2] > 0).any():
        return None
    E = data[data[:, 2] > 0, 0]
    return float(E.min()), float(E.max())


@needs_library
def test_mo100_labels_follow_the_library_files():
    """Inside the evaluated range: IAEA; fully above it: no IAEA share. Both read from the
    Tc99m file itself, so no library content is written into the test."""
    st = _run(16.0, 12.0)
    spec = xp.target_channel(st, KEY)
    rng = _evaluated_range(spec.path)
    if rng is None:
        pytest.skip(f"{spec.path} has no dxs column: no IAEA range to test")
    lo, hi = rng
    p = xp.data_provenance(st, (43, 99, 1), "port")
    if lo <= 12.0 and 16.0 <= hi:
        assert p.main(p.eoi) == xp.IAEA
    p2 = xp.data_provenance(_run(hi + 20.0, hi + 5.0), (43, 99, 1), "port")   # above the range
    tc = next(c for c in p2.channels if c.spec.product == (43, 99, 1))
    assert tc.share[xp.IAEA] == 0.0


@needs_library
def test_mo100_auto_reproduces_the_main_run():
    """Double hitting is on by default: 'auto' uses it, matches the main run's Tc-99m
    atoms at EOI and end of cooling (no self-check warning), and finds second-hit channels."""
    st = _run(16.0, 12.0)
    assert st.flaghits
    before = np.array(st.Niso[KEY], copy=True)
    p = xp.data_provenance(st, (43, 99, 1))
    assert p.solver == "hits"
    assert not any("labels may not match" in w for w in p.warnings)
    assert any(c.spec.hit != (42, 100, 0) for c in p.channels)
    assert np.array_equal(st.Niso[KEY], before)          # the main run's State is untouched


@needs_library
def test_mo100_auto_without_hits_uses_the_port():
    """Input 'hits n': 'auto' uses the port's equations, with no single-hit warning."""
    st = _run(16.0, 12.0, hits=False)
    p = xp.data_provenance(st, (43, 99, 1))
    assert p.solver == "port"
    assert not any("labels may not match" in w or "single-hit" in w for w in p.warnings)


@needs_library
def test_mo100_port_solver_leaves_the_state_untouched():
    """The port reruns on a copy: the main run's (double-hitting) inventories are unchanged,
    and the result is flagged as describing the single-hit numbers."""
    st = _run(16.0, 12.0)
    before = np.array(st.Niso[KEY], copy=True)
    p = xp.data_provenance(st, (43, 99, 1), "port")
    assert np.array_equal(st.Niso[KEY], before)
    assert any("single-hit" in w for w in p.warnings)
    assert not any("labels may not match" in w for w in p.warnings)


@needs_library
def test_mo100_solvers_agree_on_labels():
    """Port and matrix solver use the same channels at EOI, so the labels agree."""
    st = _run(16.0, 12.0)
    port = xp.data_provenance(st, (43, 99, 1), "port")
    matrix = xp.data_provenance(st, (43, 99, 1), "matrix")
    for s in xp.SOURCES:
        assert matrix.share[matrix.eoi][s] == pytest.approx(port.share[port.eoi][s], abs=0.01)


@needs_library
def test_mo100_double_hitting_with_a_chosen_window():
    """An explicit window is used as given; channels on products appear."""
    st = _run(16.0, 12.0)
    p = xp.data_provenance(st, (43, 99, 1), "hits", window=Window(2, 1, 1, 1))
    assert any(c.spec.hit != (42, 100, 0) for c in p.channels)
    assert not any("labels may not match" in w for w in p.warnings)


@needs_library
def test_mo100_two_report_times_give_the_same_weights():
    """Evaluating only EOI and end of cooling (the fast default) gives exactly the
    weights of a run over ISOTOPIA's full 101-point time grid."""
    from isotopia_py.daughters import port_window
    st = _run(16.0, 12.0)
    p = xp.data_provenance(st, (43, 99, 1))
    full = xp.MatrixSolver(st, (43, 99, 1), port_window(st))        # all 101 times
    _, sens = xp.sensitivities(full, full.channels())
    by_spec = {c.spec: c for c in p.channels}
    for spec, s in sens.items():
        assert by_spec[spec].weight[p.eoi] == pytest.approx(abs(s[full.eoi]), rel=1e-9, abs=1e-12)
        assert by_spec[spec].weight[-1] == pytest.approx(abs(s[-1]), rel=1e-9, abs=1e-12)


# ------------------------------------------------------------------------------------
# Natural targets ('mass 0'): each isotope labelled, combined by its share of the DI
# ------------------------------------------------------------------------------------

def _needs_all_mo():
    return not all((LIBS / "p" / f"Mo{A:03d}").is_dir() for A in (92, 94, 95, 96, 97, 98, 100))


@needs_library
def test_natural_mo_matches_isotopia_natural_run(tmp_path):
    """Real natural Mo (all seven isotopes): the isotope runs add up to ISOTOPIA's
    natural Tc-99m, and the isotope shares sum to 1."""
    if _needs_all_mo():
        pytest.skip("needs every natural Mo isotope in the p library")
    import io

    from isotopia_py.run import run
    lines = ["projectile p", "element Mo", "mass 0", "Ebeam 20", "Ibeam 1",
             "thickness 0.05", "Tirrad 1 d", "Tcool 1 d"]
    st = run(lines, out=io.StringIO(), outdir=str(tmp_path))
    p = xp.data_provenance(st, (43, 99, 1))
    assert not any("labels may not match" in w for w in p.warnings)
    assert sum(c[0] for c in p.isotopes.values()) == pytest.approx(1.0)


@needs_library
def test_user_copy_in_user_libs_is_labelled_user(tmp_path):
    """With 'crosspath y', a table copied into user.libs/ is what the run reads, so the
    labeller must read it too and label it user (xslibrary.resolve). The copy is the real
    library file, so the rates still match and no self-check warning appears."""
    import shutil
    st = _run(16.0, 12.0)
    lib_path = xp.target_channel(st, KEY).path
    rel = lib_path[len(st.crosspath):]
    user_copy = tmp_path / rel
    user_copy.parent.mkdir(parents=True)
    shutil.copy(lib_path, user_copy)
    st.userpath = str(tmp_path) + "/"
    spec = xp.target_channel(st, KEY)
    assert spec.user_file and spec.path == str(user_copy)
    p = xp.data_provenance(st, (43, 99, 1))
    tc = next(c for c in p.channels if c.spec.product == (43, 99, 1) and c.spec.hit == spec.hit)
    assert tc.share[xp.USER] == 1.0
    assert not any("labels may not match" in w for w in p.warnings)
