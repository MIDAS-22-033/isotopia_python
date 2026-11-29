"""Tests for xs_provenance.py (data-source labels, no uncertainty values).

The first group uses small made-up library files, so every expected share follows from
the tagging rule by hand. The last group runs p + Mo100 on the real library and derives
its expectations from the library files themselves, so it keeps passing when the
library is updated (skipped without the library).
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from test_xs_uncertainty import (
    KEY,
    LIBS,
    LinearSolver,
    fake_state,
    lib,
    needs_library,
    write_xs,
)

from isotopia_py import xs_uncertainty as xu
from isotopia_py.xs_provenance import (
    DESCRIPTION,
    RERUN_NOTE,
    ChannelSource,
    Provenance,
    channel_source,
    compare_provenance,
    data_provenance,
    report_provenance,
)

PARENT = (42, 99, -1)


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
    library, share = channel_source(xu.target_channel(st, KEY), g)
    assert library == "iaea.2024 + TENDL-2023"
    assert share[xu.IAEA] == pytest.approx(0.5) and share[xu.IAEA_EXTENDED] == pytest.approx(0.5)


def test_share_is_weighted_by_the_rate(tmp_path):
    """The share follows w * sigma, not the number of points: sigma 3x larger above 20 MeV."""
    E = np.arange(10.0, 31.0)
    write_xs(lib(tmp_path, KEY), E, np.where(E <= 20, 100.0, 300.0),
             np.where(E <= 20, 5.0, 0.0))
    st, g = fake_state(tmp_path, [15.0, 25.0], [1.0, 1.0])
    _, share = channel_source(xu.target_channel(st, KEY), g)
    assert share[xu.IAEA] == pytest.approx(0.25) and share[xu.IAEA_EXTENDED] == pytest.approx(0.75)


def test_two_column_file_is_tendl(tmp_path):
    E = np.linspace(10, 20, 11)
    write_xs(lib(tmp_path, KEY), E, np.full(11, 100.0), library="tendl.2025")
    st, g = fake_state(tmp_path, [15.0], [1.0])
    library, share = channel_source(xu.target_channel(st, KEY), g)
    assert library == "tendl.2025" and share[xu.TENDL] == 1.0


def test_xsfile_is_user(tmp_path):
    """An 'xsfile' override is labelled user, whatever its columns."""
    E = np.linspace(10, 20, 11)
    user = tmp_path / "Tc99m.loc"
    write_xs(user, E, np.full(11, 100.0), np.full(11, 5.0), library="my measurement")
    st, g = fake_state(tmp_path, [15.0], [1.0])
    st.xsfile[KEY] = str(user)
    _, share = channel_source(xu.target_channel(st, KEY), g)
    assert share[xu.USER] == 1.0


def test_zero_rate_has_no_share(tmp_path):
    """Grid entirely outside the file's range: rate 0, no source credited."""
    E = np.linspace(10, 20, 11)
    write_xs(lib(tmp_path, KEY), E, np.full(11, 100.0), library="tendl.2025")
    st, g = fake_state(tmp_path, [25.0], [1.0])
    _, share = channel_source(xu.target_channel(st, KEY), g)
    assert sum(share.values()) == 0.0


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
    p = data_provenance(st, (43, 99, 1), solver, grid=g, fd_step=1e-4)
    assert p.share[1][xu.IAEA] == pytest.approx(0.75)
    assert p.share[1][xu.TENDL] == pytest.approx(0.25)
    assert p.main(1) == xu.IAEA
    assert [c.spec.product for c in p.channels] == [(43, 99, 1), (42, 99, 0)]  # by weight
    assert p.libraries == ["iaea.2024 + TENDL-2023", "tendl.2025"]
    assert p.main(0) is None                       # no DI at t = 0: nothing to label


def test_report_has_fixed_descriptions_and_note(tmp_path):
    E = np.linspace(10, 20, 11)
    write_xs(lib(tmp_path, KEY), E, np.full(11, 100.0), library="tendl.2025")
    st, g = fake_state(tmp_path, [15.0], [1.0])
    solver = LinearSolver(st, {KEY: [0, 1.0, 1.0]}, {KEY: 100.0})
    text = report_provenance(data_provenance(st, (43, 99, 1), solver, grid=g, fd_step=1e-4))
    assert DESCRIPTION[xu.TENDL] in text and DESCRIPTION[xu.IAEA] not in text
    assert " ".join(RERUN_NOTE.split()) in " ".join(text.split())


# ------------------------------------------------------------------------------------
# Comparison sentences: one fixed sentence per rule
# ------------------------------------------------------------------------------------

def _prov(route: str, main: str | None) -> Provenance:
    """A Provenance whose share at EOI is 100% `main` (or nothing produced)."""
    share = {s: float(s == main) for s in xu.SOURCES}
    return Provenance(route, (43, 99, 1), "test", np.array([0.0, 1.0]), 1, [],
                      [share, share], [])


@pytest.mark.parametrize("ma, mb, expected", [
    (xu.IAEA, xu.IAEA, "Both routes rest mainly on IAEA recommended data"),
    (xu.TENDL, xu.TENDL, "Both routes rest mainly on the same kind of data"),
    (xu.IAEA, xu.TENDL, "may come from the different kinds of data"),
    (None, xu.IAEA, "is not produced by A"),
])
def test_comparison_rules(ma, mb, expected):
    assert expected in compare_provenance(_prov("A", ma), _prov("B", mb))


def test_same_situation_gives_same_sentence():
    """Fixed rules: the sentence depends only on the main sources, not on other details."""
    one = compare_provenance(_prov("A", xu.TENDL), _prov("B", xu.TENDL))
    two = compare_provenance(_prov("C", xu.TENDL), _prov("D", xu.TENDL))
    assert one == two


# ------------------------------------------------------------------------------------
# p + Mo100 -> Tc-99m on the real library; expectations read from the library files
# ------------------------------------------------------------------------------------

def _run(ebeam: float, eback: float):
    from isotopia_py.run import run
    lines = ["projectile p", "element Mo", "mass 100",
             f"Ebeam {ebeam}", f"Eback {eback}", "Ibeam 0.15"]
    with tempfile.TemporaryDirectory() as outdir, open(Path(outdir) / "out.txt", "w") as out:
        return run(lines, out=out, outdir=outdir)


def _evaluated_range(path: str) -> tuple[float, float] | None:
    """(lowest, highest) energy with dxs > 0 in a library file; None if it has no dxs."""
    _, data = xu.read_xs_file(path)
    if data.shape[1] < 3 or not (data[:, 2] > 0).any():
        return None
    E = data[data[:, 2] > 0, 0]
    return float(E.min()), float(E.max())


@needs_library
def test_mo100_labels_follow_the_library_files():
    """Inside the evaluated range: IAEA; fully above it: no IAEA share. Both read from the
    Tc99m file itself, so no library content is written into the test."""
    path = str(LIBS / "p" / "Mo100")
    st = _run(16.0, 12.0)
    spec = xu.target_channel(st, (43, 99, 1))
    rng = _evaluated_range(spec.path)
    if rng is None:
        pytest.skip(f"{spec.path} has no dxs column: no IAEA range to test")
    lo, hi = rng
    p = data_provenance(st, (43, 99, 1), "port")
    if lo <= 12.0 and 16.0 <= hi:
        assert p.main(p.eoi) == xu.IAEA
    st2 = _run(hi + 20.0, hi + 5.0)              # a window entirely above the range
    p2 = data_provenance(st2, (43, 99, 1), "port")
    tc = next(c for c in p2.channels if c.spec.product == (43, 99, 1))
    assert tc.share[xu.IAEA] == 0.0 and path in tc.spec.path


@needs_library
def test_mo100_solvers_agree_on_labels():
    """Port and matrix solver use the same channels at EOI, so the labels agree."""
    st = _run(16.0, 12.0)
    port = data_provenance(st, (43, 99, 1), "port")
    matrix = data_provenance(st, (43, 99, 1), "matrix")
    for s in xu.SOURCES:
        assert matrix.share[matrix.eoi][s] == pytest.approx(port.share[port.eoi][s], abs=0.01)


def test_channel_source_main():
    c = ChannelSource(None, "x", {xu.IAEA: 0.3, xu.TENDL: 0.7}, np.zeros(1))
    assert c.main == xu.TENDL
