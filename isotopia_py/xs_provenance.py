"""Where the cross sections behind a desired isotope (DI) come from, for one route.

Not in the Fortran. For a route the port has already run, this module lists every
reaction channel that can feed the DI and says, without attaching any uncertainty value,
which kind of cross-section data each one rests on:

    IAEA            IAEA recommended cross section, evaluated directly from selected
                    measurements (Pade fits, no nuclear model). About 150 medical-isotope
                    reactions, over a limited energy range (manual Section 5.2).
    IAEA-extended   The same file outside the evaluated energy range: TENDL, scaled to
                    join the IAEA curve at its first or last point (manual Section 5.2).
    TENDL           TENDL nuclear-model calculation (TALYS). Used for every channel and
                    energy that the IAEA database does not cover.
    user            A file given with the 'xsfile' keyword.

Where the IAEA evaluation exists ISOTOPIA prefers it to TENDL: the manual calls a global
library not always the best description of an individual channel (Section 5.2) and the
IAEA database "indispensable" for the channels it covers (Section 8). The labels state
the source only; they do not say how far any cross section may be off.

How the labels are found (every rule reads the installed library, so the labels follow a
new library version with no code change):

1. Channels         The solver (port, matrix, or matrix with double hitting) lists the
                    channels whose product is the DI or can decay or react into it
                    (xs_uncertainty.PortSolver / MatrixSolver).
2. Source per point Each channel's file is read and every energy point of the rate
                    integral is tagged (xs_uncertainty.source_tags): file type from its
                    header and columns, evaluated range from where dxs > 0.
3. Channel share    The share of the channel's reaction rate coming from each source:
                    the rate is sum_k w_k sigma_k (manual Eq. 4.20 / 4.11), so each grid
                    point's term w_k sigma_k is credited to that point's source.
4. Route share      Channels are weighted by how strongly the DI amount depends on them,
                    |s_c| with s_c = dlnN/dlnR_c (finite differences through the solver),
                    at EOI and after cooling. For a channel that makes the DI directly,
                    s_c is close to its fraction of the DI atoms.

Units: energies MeV, times s, amounts atoms.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass, field

import numpy as np

from .daughters import RateGrid, Window, check_rate_grid, rate_grid
from .xs_uncertainty import (
    IAEA,
    IAEA_EXTENDED,
    MB_TO_CM2,
    SOURCES,
    TENDL,
    USER,
    ChannelSpec,
    Settings,
    Solver,
    _label,
    make_solver,
    route_name,
    sensitivities,
    source_tags,
)

Nuclide = tuple[int, int, int]    # (Z, A, I), I = 0 ground, 1 first isomer, ...

# One fixed description per source, used in every report (fixed rules: the same data
# situation always gives the same words).
DESCRIPTION = {
    IAEA: "IAEA recommended data (evaluated from measurements)",
    IAEA_EXTENDED: "TENDL scaled to the IAEA evaluation (outside its evaluated energy range)",
    TENDL: "TENDL nuclear-model calculation",
    USER: "user-supplied file (xsfile keyword)",
}

RERUN_NOTE = ("The DI yield depends directly on these cross sections. If better "
              "cross-section data exist for your application, supply them with the "
              "xsfile keyword and rerun.")


# =====================================================================================
# 1. Results
# =====================================================================================

@dataclass
class ChannelSource:
    """Data sources of one channel over the beam's energies.

    Attributes
    ----------
    spec : ChannelSpec
    library : str
        The file's 'library:' header line, e.g. "iaea.2024 + TENDL-2023".
    share : dict of str to float
        Fraction of the channel's reaction rate from each source (sum 1; all 0 if the
        rate is 0).
    weight : ndarray
        |s_c| at the output times: how strongly the DI amount depends on this channel.
    """

    spec: ChannelSpec
    library: str
    share: dict[str, float]
    weight: np.ndarray

    @property
    def main(self) -> str:
        """The source with the largest share."""
        return max(self.share, key=self.share.get)


@dataclass
class Provenance:
    """Data sources behind the DI amount for one route.

    Attributes
    ----------
    route : str
        e.g. "p + Mo100, 16 -> 12 MeV".
    di : Nuclide
    solver : str
    times : ndarray
        Output times [s]; `eoi` indexes the end of irradiation, the last entry is the
        end of cooling.
    eoi : int
    channels : list of ChannelSource
        Sorted by weight at EOI, largest first.
    share : ndarray of dict
        share[t][source]: fraction of the DI's dependence on cross sections that rests
        on each source, at each output time (sum 1 where the DI is produced).
    libraries : list of str
        Distinct 'library:' header lines of the files read.
    warnings : list of str
    """

    route: str
    di: Nuclide
    solver: str
    times: np.ndarray
    eoi: int
    channels: list[ChannelSource]
    share: list[dict[str, float]]
    libraries: list[str]
    warnings: list[str] = field(default_factory=list)

    def main(self, t: int) -> str | None:
        """Source with the largest share at time index t; None if the DI is not made."""
        s = self.share[t]
        return max(s, key=s.get) if sum(s.values()) > 0 else None


# =====================================================================================
# 2. Building the labels
# =====================================================================================

def channel_source(spec: ChannelSpec, grid: RateGrid) -> tuple[str, dict[str, float]]:
    """Library header and per-source share of one channel's reaction rate.

    Each grid point contributes scale * w_k * sigma_k * 1e-27 to the rate (manual
    Eq. 4.20 for charged particles, Eq. 4.11 for neutrons and photons); that term is
    credited to the point's source.
    """
    tags = source_tags(spec, grid.energies)
    contrib = grid.scale * grid.weights * tags.sigma * MB_TO_CM2
    R = float(contrib.sum())
    share = {s: float(contrib[tags.source == s].sum() / R) if R > 0 else 0.0 for s in SOURCES}
    return tags.library, share


def data_provenance(st, di: Nuclide, solver: str | Solver = "port",
                    window: Window | None = None, grid: RateGrid | None = None,
                    fd_step: float | None = None) -> Provenance:
    """Which cross-section data the DI amount of the route just run rests on.

    Parameters
    ----------
    st : State
        Port state after isotopia_py.run.run (single-isotope target).
    di : Nuclide
        Desired isotope (Z, A, I), e.g. (43, 99, 1) for Tc-99m.
    solver : "port", "matrix", "hits" or a Solver
        Use the solver that produces the numbers you report. "hits" needs `window`.
    window : daughters.Window, optional
        Network limit for solver="hits".
    grid : daughters.RateGrid, optional
        Default: daughters.rate_grid(st), checked against the port's rates.
    fd_step : float, optional
        Finite-difference step for the weights; default fd_step in
        xs_uncertainty_defaults.json.

    Returns
    -------
    Provenance
    """
    if grid is None:
        grid = rate_grid(st)
        check_rate_grid(st, grid)           # raises if the weights do not match the port
    name, solver = make_solver(st, di, solver, window)
    h = fd_step if fd_step is not None else Settings.load().fd_step

    # --- Source shares of every channel that can feed the DI ---------------------------
    specs = solver.channels()
    sources = {s: channel_source(s, grid) for s in specs}

    # --- Weights: how strongly the DI amount depends on each channel -------------------
    N0, sens = sensitivities(solver, specs, h)
    channels = [ChannelSource(s, sources[s][0], sources[s][1], np.abs(sens[s])) for s in specs]
    channels.sort(key=lambda c: -c.weight[solver.eoi])

    # --- Route share at every output time: weighted sum of the channel shares ----------
    share = []
    for t in range(len(N0)):
        total = sum(c.weight[t] for c in channels)
        share.append({src: (sum(c.weight[t] * c.share[src] for c in channels) / total
                            if total > 0 else 0.0) for src in SOURCES})

    warnings = list(solver.warnings)
    if not specs or N0[solver.eoi] <= 0:
        warnings.append(f"{_label(di)}: not produced in this route; no data sources to label")
    libraries = sorted({c.library for c in channels})
    return Provenance(route_name(st), di, name, solver.times, solver.eoi, channels, share,
                      libraries, warnings)


# =====================================================================================
# 3. Text output and route comparison (fixed wording)
# =====================================================================================

def _shares(share: dict[str, float]) -> str:
    """'IAEA 98% | IAEA-extended 2%', sources below 0.05% left out."""
    return " | ".join(f"{s} {100 * v:.0f}%" for s, v in share.items() if v >= 5e-4) or "none"


def report_provenance(p: Provenance) -> str:
    """Plain-text report: data sources at EOI and after cooling, per channel, and the note."""
    e, end = p.eoi, len(p.times) - 1
    lines = [
        f"Cross-section data behind {_label(p.di)}: {p.route} (solver: {p.solver})",
        f"  Libraries read: {', '.join(p.libraries) or 'none'}",
        f"  At EOI:        {_shares(p.share[e])}",
        f"  After cooling: {_shares(p.share[end])}",
        "",
        (f"  {'Channel':28s}{'Data source over the beam energies':42s}"
         f"{'Weight EOI':>11s}{'Weight cooled':>15s}"),
    ]
    shown = [c for c in p.channels if max(c.weight[e], c.weight[end]) >= 1e-4]
    for c in shown:
        lines.append(f"  {c.spec.name:28s}{_shares(c.share):42s}"
                     f"{c.weight[e]:11.4f}{c.weight[end]:15.4f}")
    if len(shown) < len(p.channels):
        lines.append(f"  ... and {len(p.channels) - len(shown)} more channel(s) with weight "
                     "below 1e-4 at both times")
    lines += ["", "  Weight: % change of the DI amount per % change of that channel's rate.",
              "  Sources:"]
    used = {s for c in p.channels for s, v in c.share.items() if v > 0}
    lines += [f"    {s:14s}{DESCRIPTION[s]}" for s in SOURCES if s in used]
    lines += [""] + textwrap.wrap(RERUN_NOTE, 88, initial_indent="  ", subsequent_indent="  ")
    if p.warnings:
        lines += ["", "  Warnings"] + [f"  - {w}" for w in p.warnings]
    return "\n".join(lines) + "\n"


def compare_provenance(a: Provenance, b: Provenance, when: str = "eoi") -> str:
    """Fixed sentences describing the data behind two routes to the same DI.

    The "main" source of a route is the one with the largest share at the chosen time.
    The rules, in order:
      either route does not make the DI      -> say so
      both main sources IAEA                 -> both rest mainly on evaluated data
      same main source otherwise             -> both rest mainly on that kind of data
      different main sources                 -> name both; part of the difference in
                                                yield may come from the data
    """
    ta = a.eoi if when == "eoi" else len(a.times) - 1
    tb = b.eoi if when == "eoi" else len(b.times) - 1
    ma, mb = a.main(ta), b.main(tb)
    if ma is None or mb is None:
        which = a.route if ma is None else b.route
        return f"{_label(a.di)} is not produced by {which}; no comparison of data sources."
    da, db = DESCRIPTION[ma], DESCRIPTION[mb]
    if ma == mb == IAEA:
        return (f"Both routes rest mainly on {da}, which ISOTOPIA prefers wherever it "
                "exists (manual Section 5.2).")
    if ma == mb:
        return (f"Both routes rest mainly on the same kind of data: {da}. This program "
                "does not check those cross sections against measurements.")
    return (f"{a.route} rests mainly on {da}; {b.route} rests mainly on {db}. Part of the "
            "difference in yield between these routes may come from the different kinds "
            "of data rather than from the routes themselves.")
