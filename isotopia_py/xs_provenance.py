"""Where the cross sections behind a desired isotope (DI) come from, for one route.

Extension 6. Not in ISOTOPIA 2.23. For a route the port has already run, this module lists
every reaction channel that can feed the DI and says, without attaching any uncertainty
value, which kind of cross-section data each one rests on:

    IAEA            IAEA recommended cross section, evaluated directly from selected
                    measurements (Pade fits, no nuclear model). About 150 medical-isotope
                    reactions, over a limited energy range (ISOTOPIA 2.23 manual, Section 5.2).
    IAEA-extended   The same file outside the evaluated energy range: TENDL, scaled to
                    join the IAEA curve at its first or last point (ISOTOPIA 2.23 manual, Section 5.2).
    TENDL           TENDL nuclear-model calculation (TALYS). Used for every channel and
                    energy that the IAEA database does not cover.
    user            A file given with the 'xsfile' keyword (ISOTOPIA 2.23 manual, Section
                    6.1), or the user's copy of a table in user.libs/ ('crosspath y').

Where the IAEA evaluation exists ISOTOPIA prefers it to TENDL: the ISOTOPIA 2.23 manual calls a global
library not always the best description of an individual channel (Section 5.2) and the
IAEA database indispensable for the channels it covers (Section 8). The labels state the
source only; they do not say how far any cross section may be off.

Overview (every rule reads the installed library, so the labels follow a new library
version with no code change):

1. Channels         A solver lists the channels (hit nuclide -> product) whose product is
                    the DI or can decay or react into it:
                      "auto"    (default) the solver the main run used: "hits" with the
                                run's own window (daughters.port_window) when double
                                hitting is on (the default; kinetics.equations), "port"
                                when the input says 'hits n'
                      "port"    the port's analytic equations (kinetics._equations): the DI
                                and its one beta parent, made from the target
                      "matrix"  Nate's matrix solver (irradiation.py), target reactions only
                      "hits"    the matrix solver with every product hit too (daughters.py,
                                double hitting); window default daughters.port_window(st)
2. Source per point Each channel's file is read and every energy point of the rate
                    integral is tagged: file type from its header and columns, IAEA
                    evaluated range from where dxs > 0 (source_tags).
3. Channel share    The rate is R = scale * sum_k w_k sigma_k * 1e-27 (ISOTOPIA 2.23 manual, Eq. 4.20 for
                    charged particles, Eq. 4.11 for neutrons and photons; grid and weights
                    from daughters.rate_grid). Each term is credited to its point's source.
4. Route share      Channels are weighted by |s_c|, s_c = dlnN/dlnR_c, the % change of the
                    DI amount per % change of that rate, found by rerunning the solver with
                    one rate scaled (finite differences). For a channel that makes the DI
                    directly, s_c is close to its fraction of the DI atoms.
5. Natural targets  ISOTOPIA's natural result is the abundance-weighted sum of one run per
                    isotope, each isotope seeing the natural material (run.natural,
                    kinetics.activities; density rho_nat * A / M_nat). Each isotope is run
                    and labelled on its own (steps 1-4), and the labels are combined with
                    the isotope's share of the DI, c_k = a_k N_k / sum_j a_j N_j. A
                    channel's weight for the natural target is c_k * s_c (natural_provenance).

Units: energies MeV, cross sections mb in the files (converted with 1e-27 exactly where
the port does), rates s^-1, times s, amounts atoms.
"""
from __future__ import annotations

import copy
import io
import os
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from . import xslibrary
from .constants import NUMTIME, PARSYM, nuc
from .daughters import RateGrid, Window, _residual_files, check_rate_grid, rate_grid

Key = tuple[int, int, int]        # ISOTOPIA's (Z, A, is), is = -1 total, 0 ground, 1 isomer, ...
Nuclide = tuple[int, int, int]    # project convention (Z, A, I), I = 0 ground, 1 first isomer

MB_TO_CM2 = 1e-27                 # the port's own conversion factor (rates.py)
FD_STEP = 1e-4                    # relative rate change for the finite differences
SELFCHECK_RTOL = 1e-3             # rebuilt rate vs the solver's rate
MAIN_RUN_RTOL = 1e-6              # DI atoms of the "auto" solver vs the main run's
NATURAL_RTOL = 1e-5               # sum of isotope runs vs ISOTOPIA's natural total (float32
                                  # rounding; 4e-7 measured for p + natural Mo)

# Data-source tags, attached to every energy point of every channel
IAEA, IAEA_EXTENDED, TENDL, USER = "IAEA", "IAEA-extended", "TENDL", "user"
SOURCES = (IAEA, IAEA_EXTENDED, TENDL, USER)

# One fixed description per source, used in every report (fixed rules: the same data
# situation always gives the same words).
DESCRIPTION = {
    IAEA: "IAEA recommended data (evaluated from measurements)",
    IAEA_EXTENDED: "TENDL scaled to the IAEA evaluation (outside its evaluated energy range)",
    TENDL: "TENDL nuclear-model calculation",
    USER: "user-supplied file (xsfile keyword or user.libs/)",
}

RERUN_NOTE = ("The DI yield depends directly on these cross sections. If better "
              "cross-section data exist for your application, supply them with the "
              "xsfile keyword or in user.libs/ (crosspath y) and rerun.")


# =====================================================================================
# 1. Channels and their files
# =====================================================================================

@dataclass(frozen=True)
class ChannelSpec:
    """One reaction channel: `hit` -> `product`.

    Attributes
    ----------
    hit : Nuclide
        The nuclide hit by the beam (the target, or a product when double hitting).
    product : Nuclide
        The product (Z, A, I).
    path : str
        Cross-section file of the channel.
    R_solver : float
        The rate the solver uses for this channel [s^-1 per atom of `hit`], to check
        that the labelled rate is the one the solver used.
    user_file : bool
        True if the file came from the 'xsfile' keyword.
    """

    hit: Nuclide
    product: Nuclide
    path: str
    R_solver: float
    user_file: bool = False

    @property
    def name(self) -> str:
        return f"{_label(self.hit)} -> {_label(self.product)}"


def port_key(st, nuclide: Nuclide) -> Key:
    """ISOTOPIA key of a nuclide (Z, A, I): (Z, A, -1) unless the nuclide has isomers."""
    z, a, i = nuclide
    return (z, a, i) if st.Nisomer[(z, a)] >= 0 else (z, a, -1)


def _library_or_user(st, path: str) -> tuple[str, bool]:
    """(file the run read, True if it is the user's copy) for a default-library table.

    xslibrary.resolve returns the user.libs/ copy when 'crosspath y' is set and the copy
    exists, else the library path unchanged.
    """
    read = xslibrary.resolve(st, path) if getattr(st, "userpath", "") else path
    return read, read != path


def target_channel(st, key: Key) -> ChannelSpec:
    """The target -> product channel for ISOTOPIA key `key`, as data.crosssections reads it.

    An 'xsfile' keyword overrides the library file (data.py, crosssections). With
    'crosspath y', a copy of the table in user.libs/ is read instead of the library's
    (xslibrary.resolve, as data.crosssections does); both count as user files.
    """
    iz, ia, is_ = key
    override = st.xsfile.get(key, "").strip()
    if override:
        path, user = override, True
    else:
        ZA = f"{iz:03d}{ia:03d}" + {0: "g", 1: "m", 2: "n"}.get(is_, "")
        name = f"{PARSYM[st.k0]}-{st.nuclide}-rp{ZA}.{st.libname}"
        path, user = _library_or_user(st, os.path.join(st.xspath, "residual", name))
    target = (st.Ztarget, st.Atarget, 0)
    return ChannelSpec(target, (iz, ia, max(is_, 0)), path, float(st.reaction_rate[key]), user)


# =====================================================================================
# 2. Data source of every energy point of one channel
# =====================================================================================

def read_xs_file(path: str) -> tuple[dict[str, str], np.ndarray]:
    """Read a YANDF cross-section table, keeping every column.

    Returns the header as {key: value} (e.g. 'library', 'source') and the data as an
    array with one row per energy: E [MeV], xs [mb] and, if present, dxs [mb]. The port's
    reader (data._read_xs_table) keeps only the first two columns.
    """
    header: dict[str, str] = {}
    rows: list[list[float]] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                # '# library: tendl.2025' -> header['library'] = 'tendl.2025'
                text = line.lstrip("#").strip()
                if ":" in text:
                    name, _, value = text.partition(":")
                    header.setdefault(name.strip(), value.strip())
                continue
            rows.append([float(x) for x in line.split()[:3]])
    width = min(len(r) for r in rows) if rows else 2
    return header, np.array([r[:width] for r in rows], dtype=float).reshape(-1, width)


def _on_grid(Elib: np.ndarray, ylib: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Linear interpolation onto the grid, zero outside [Elib[0], Elib[-1]).

    Same rule as the port's rate loop (locate + pol1) and daughters.RateGrid.rate.
    """
    if len(Elib) < 2:
        return np.zeros_like(E)
    inside = (E >= Elib[0]) & (E < Elib[-1])
    return np.where(inside, np.interp(E, Elib, ylib), 0.0)


@dataclass
class SourceTags:
    """A channel's cross section on the grid and the data source of every grid point.

    Attributes
    ----------
    library : str
        The file's 'library:' header line, "unknown" if absent.
    sigma : ndarray
        Cross section on the grid energies [mb]; zero outside the file's range.
    source : ndarray of str
        IAEA, IAEA-extended, TENDL or user at every grid point.
    """

    library: str
    sigma: np.ndarray
    source: np.ndarray


def source_tags(spec: ChannelSpec, E: np.ndarray) -> SourceTags:
    """Read a channel's file and tag every grid energy [MeV] with its data source.

    The rule, decided from the file alone, never from its name:
    - user file ('xsfile' keyword)          -> user
    - 3 columns, point where dxs > 0        -> IAEA (inside the evaluated range)
    - 3 columns, point where dxs = 0        -> IAEA-extended (TENDL scaled to the IAEA
                                               end point; ISOTOPIA writes dxs = 0 there,
                                               ISOTOPIA 2.23 manual, Section 5.3)
    - 2 columns                             -> TENDL
    """
    header, data = read_xs_file(spec.path)
    sigma = _on_grid(data[:, 0], data[:, 1], E)
    if spec.user_file:
        source = np.full(E.shape, USER, dtype=object)
    elif data.shape[1] >= 3:
        # A grid point is evaluated only if both library points around it have dxs > 0
        # (interpolating the 0/1 flag gives exactly 1 only then).
        evaluated = _on_grid(data[:, 0], (data[:, 2] > 0).astype(float), E) > 0.999
        source = np.where(evaluated, IAEA, IAEA_EXTENDED).astype(object)
    else:
        source = np.full(E.shape, TENDL, dtype=object)
    return SourceTags(header.get("library", "unknown"), sigma, source)


def channel_source(spec: ChannelSpec, grid: RateGrid) -> tuple[str, dict[str, float], list[str]]:
    """Library header, per-source share of one channel's rate, and warnings.

    Each grid point contributes scale * w_k * sigma_k * 1e-27 to the rate (ISOTOPIA 2.23 manual,
    Eq. 4.20; Eq. 4.11 for neutrons and photons); that term is credited to the point's
    source. If the rebuilt rate differs from the solver's, the labels would describe a
    different number from the one reported, so a warning is given.
    """
    tags = source_tags(spec, grid.energies)
    contrib = grid.scale * grid.weights * tags.sigma * MB_TO_CM2
    R = float(contrib.sum())
    share = {s: float(contrib[tags.source == s].sum() / R) if R > 0 else 0.0 for s in SOURCES}
    warnings = []
    if spec.R_solver > 0 and abs(R / spec.R_solver - 1) > SELFCHECK_RTOL:
        warnings.append(f"{spec.name}: rate rebuilt from {spec.path} is {R:.6e} s^-1, the "
                        f"solver's is {spec.R_solver:.6e} s^-1; labels may not match")
    return tags.library, share, warnings


# =====================================================================================
# 3. Solvers: which channels feed the DI, and how strongly the DI depends on each
# =====================================================================================

class Solver(Protocol):
    """What data_provenance needs from a kinetics solver.

    Any object with these attributes and methods works (a Protocol is an agreed list of
    methods, not a base class to inherit from).
    """

    times: np.ndarray            # output times [s]
    eoi: int                     # index of the end of irradiation in `times`
    warnings: list[str]          # the solver's own warnings (truncated chains, ...)

    def channels(self) -> list[ChannelSpec]:
        """Channels whose rate can change the DI amount."""

    def di_atoms(self, scale: dict[ChannelSpec, float]) -> np.ndarray:
        """DI atoms at `times`, with the rate of each channel in `scale` multiplied by its value."""


class PortSolver:
    """The port's own single-hit kinetics (kinetics._equations, ISOTOPIA's analytic solution).

    The port feeds a product from the target and from one beta parent (Z-1 or Z+1, same
    A), with the defects listed in isotopia_compat.py. Since double hitting became
    the default, the main run replaces these inventories with the matrix solver's
    (kinetics.equations); this solver describes the single-hit result ('hits n').

    How the rerun works: kinetics._equations recomputes every inventory from
    st.reaction_rate. It runs on a working copy of the State (_working_copy), so the
    State the main run produced is never changed. Only single-isotope targets are
    supported (a natural target keeps running sums).
    """

    def __init__(self, st, di: Nuclide):
        from .kinetics import _equations
        if st.flagnatural:
            raise NotImplementedError("natural targets: call data_provenance inside the "
                                      "isotope loop of run.natural (not implemented yet)")
        self.st, self._equations = st, _equations
        self.work = _working_copy(st)
        self.di = port_key(st, di)
        self.times = np.asarray(st.Tgrid[: NUMTIME + 1], dtype=float)
        self.eoi = st.Ntime
        self.warnings: list[str] = []
        if getattr(st, "flaghits", False):
            self.warnings.append("solver 'port' labels the single-hit result; this run "
                                 "reports double-hitting results (use solver 'auto')")
        self._keys: dict[ChannelSpec, Key] = {}

    def channels(self) -> list[ChannelSpec]:
        st, (z, a, _) = self.st, self.di
        keys = [self.di]
        if st.flagdecay:
            # Same parent rule as kinetics._equations: beta- parent at Z-1, beta+ at Z+1
            for isob, rt in ((-1, 1), (1, 2)):
                for is_p in range(-1, st.Nisomer[(z + isob, a)] + 1):
                    pkey = (z + isob, a, is_p)
                    if st.rtyp[pkey] == rt:
                        keys.append(pkey)
        specs = []
        for k in keys:
            if float(st.reaction_rate[k]) > 0:
                spec = target_channel(st, k)
                self._keys[spec] = k
                specs.append(spec)
        return specs

    def di_atoms(self, scale: dict[ChannelSpec, float]) -> np.ndarray:
        work = self.work
        keys = {self._keys[s]: f for s, f in scale.items()}
        saved = {k: work.reaction_rate[k] for k in keys}
        try:
            for k, f in keys.items():
                work.reaction_rate[k] = np.float32(float(saved[k]) * f)
            with np.errstate(all="ignore"):     # as kinetics.equations runs it
                self._equations(work)
            return np.asarray(work.Niso[self.di][: NUMTIME + 1], dtype=float).copy()
        finally:
            for k, r in saved.items():
                work.reaction_rate[k] = r


def _working_copy(st):
    """A copy of the State whose arrays can be changed without touching `st`.

    Every field is deep-copied (copy.deepcopy copies nested dicts and arrays too) except
    those that cannot be copied, such as the open output file, which are shared.
    """
    work = copy.copy(st)
    for name, value in vars(st).items():
        try:
            setattr(work, name, copy.deepcopy(value))
        except TypeError:
            pass
    return work


class MatrixSolver:
    """Nate's matrix solver (irradiation.irradiate), optionally with double hitting.

    window = None: only the target is hit (Irradiation.from_state), as in ISOTOPIA.
    window = daughters.Window(...): every nuclide in the window is hit too
    (daughters.hit_reactions), so products can be made by second and later hits.

    The channels are those whose product can reach the DI through decay or reactions:
    the DI's ancestors in the network matrix A + R. One rate is scaled per rerun on a
    copy of the reactions; nothing in Nate's code is edited.
    """

    def __init__(self, st, di: Nuclide, window: Window | None = None, times=None):
        from .daughters import hit_reactions
        from .decaylib import OUTSIDE, DecayLibrary
        from .inputdeck import data_directories
        from .irradiation import Irradiation, irradiate, isotopia_times
        from .matrix import Reactions, build_chain

        if st.flagnatural:
            raise NotImplementedError("natural targets are not implemented yet")
        self.st, self.di, self._irradiate, self._Reactions = st, di, irradiate, Reactions
        # The decay data next to files/abundance, found as the port finds them
        # (inputdeck.data_directories): this also works when files/ is inside the
        # repository, which decaylib.default_decay_dir does not look for yet.
        self.library = DecayLibrary(Path(data_directories()[0]) / "files" / "decay")
        self.irr = Irradiation.from_state(st)
        self.warnings: list[str] = []
        if window is None:
            self.reactions = {self.irr.target: Reactions(self.irr.burnup, self.irr.rates)}
        else:
            self.reactions, self.warnings = hit_reactions(st, self.irr, window, self.library)
        self.times = np.asarray(list(times) if times is not None else isotopia_times(st), float)
        self.eoi = int(np.searchsorted(self.times, self.irr.t_irr, side="right") - 1)

        # --- The DI's ancestors: walk the network matrix upstream from the DI -----------
        net = build_chain([self.irr.target], self.library, "warn", reactions=self.reactions)
        M = np.asarray(net.A) + np.asarray(net.R)    # M[i, j] > 0: j feeds i
        found = set()
        if di in net.index:
            found, todo = {di}, [di]
            while todo:
                i = net.index[todo.pop()]
                for j in np.nonzero(M[i])[0]:
                    parent = net.nuclides[j]
                    if j != i and parent not in found:
                        found.add(parent)
                        todo.append(parent)

        # --- Channels whose product is the DI or an ancestor of it ----------------------
        self._specs: list[ChannelSpec] = []
        target = self.irr.target
        for hit, rx in self.reactions.items():
            files = None if hit == target else _residual_files(st, hit)[0]
            for product, rate in rx.products.items():
                if product == OUTSIDE or product not in found or rate <= 0:
                    continue
                if hit == target:
                    spec = target_channel(st, port_key(st, product))
                    spec = ChannelSpec(hit, product, spec.path, rate, spec.user_file)
                else:
                    path, user = _library_or_user(st, files[product])
                    spec = ChannelSpec(hit, product, path, rate, user)
                self._specs.append(spec)

    def channels(self) -> list[ChannelSpec]:
        return list(self._specs)

    def di_atoms(self, scale: dict[ChannelSpec, float]) -> np.ndarray:
        reactions = dict(self.reactions)
        for spec, f in scale.items():
            rx = reactions[spec.hit]
            products = dict(rx.products)
            products[spec.product] = products[spec.product] * f
            reactions[spec.hit] = self._Reactions(rx.loss, products)
        inv = self._irradiate(self.irr, self.times, self.library, "warn", reactions=reactions)
        return np.asarray(inv[self.di], dtype=float)


def make_solver(st, di: Nuclide, solver: str | Solver = "auto",
                window: Window | None = None) -> tuple[str, Solver]:
    """Return (name, Solver) for solver = "auto", "port", "matrix", "hits" or a Solver object.

    "auto" picks the solver whose numbers the main run reports: "hits" with the run's
    own window when double hitting is on (st.flaghits, the default since the team's
    pull request #7), otherwise "port". "hits" without a window uses that same window.

    The matrix solvers are evaluated only at the two times the report uses, end of
    irradiation and end of cooling (report_times). The matrix exponential is exact at
    any time, so this changes no number; it makes each rerun about 20 times faster.
    """
    from .daughters import port_window
    if solver == "auto":
        solver = "hits" if getattr(st, "flaghits", False) else "port"
    name = solver if isinstance(solver, str) else type(solver).__name__
    if solver == "port":
        solver = PortSolver(st, di)
    elif solver == "matrix":
        solver = MatrixSolver(st, di, times=report_times(st))
    elif solver == "hits":
        solver = MatrixSolver(st, di, window or port_window(st), times=report_times(st))
    return name, solver


def report_times(st) -> np.ndarray:
    """End of irradiation and end of cooling [s], on ISOTOPIA's own time grid (st.Tgrid)."""
    grid = np.asarray(st.Tgrid[: NUMTIME + 1], dtype=float)
    return grid[[st.Ntime, NUMTIME]]


def sensitivities(solver: Solver, specs: list[ChannelSpec], h: float = FD_STEP):
    """DI atoms N0 at the solver's times, and s_c(t) = dlnN/dlnR_c for every channel.

    Central finite differences: s_c = [N(R_c(1+h)) - N(R_c(1-h))] / (2 h N), the %
    change of N per % change of R_c (0 where N = 0).
    """
    N0 = solver.di_atoms({})
    sens: dict[ChannelSpec, np.ndarray] = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for s in specs:
            up, down = solver.di_atoms({s: 1 + h}), solver.di_atoms({s: 1 - h})
            sens[s] = np.where(N0 > 0, (up - down) / (2 * h * N0), 0.0)
    return N0, sens


# =====================================================================================
# 4. Results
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
    share : list of dict
        share[t][source]: fraction of the DI's dependence on cross sections that rests
        on each source, at each output time (sum 1 where the DI is produced).
    libraries : list of str
        Distinct 'library:' header lines of the files read.
    warnings : list of str
    atoms : ndarray
        DI atoms at `times` from the labelled calculation.
    isotopes : dict of str to ndarray
        Natural targets only: each isotope's share of the DI at `times`, e.g.
        {"Mo100": array([0.999, 0.999]), ...}; empty for a single-isotope target.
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
    atoms: np.ndarray = field(default_factory=lambda: np.zeros(0))
    isotopes: dict[str, np.ndarray] = field(default_factory=dict)

    def main(self, t: int) -> str | None:
        """Source with the largest share at time index t; None if the DI is not made."""
        s = self.share[t]
        return max(s, key=s.get) if sum(s.values()) > 0 else None


# =====================================================================================
# 5. Building the labels for a route
# =====================================================================================

def data_provenance(st, di: Nuclide, solver: str | Solver = "auto",
                    window: Window | None = None, grid: RateGrid | None = None,
                    fd_step: float = FD_STEP) -> Provenance:
    """Which cross-section data the DI amount of the route just run rests on.

    Parameters
    ----------
    st : State
        Port state after isotopia_py.run.run (single-isotope target).
    di : Nuclide
        Desired isotope (Z, A, I), e.g. (43, 99, 1) for Tc-99m.
    solver : "auto", "port", "matrix", "hits" or a Solver
        Default "auto": the solver whose numbers the main run reports (see make_solver).
    window : daughters.Window, optional
        Network limit for solver="hits"; default daughters.port_window(st), as the main
        run uses.
    grid : daughters.RateGrid, optional
        Default: daughters.rate_grid(st), checked against the port's rates.
    fd_step : float
        Relative rate change for the finite differences (dimensionless).

    Returns
    -------
    Provenance

    A natural target ('mass 0') is labelled isotope by isotope (natural_provenance).
    """
    if getattr(st, "flagnatural", False):
        return natural_provenance(st, di, solver, window, fd_step)
    if grid is None:
        grid = rate_grid(st)
        check_rate_grid(st, grid)           # raises if the weights do not match the port
    reproduces_main_run = (solver in ("auto", "hits") and window is None
                           and getattr(st, "flaghits", False))
    name, solver = make_solver(st, di, solver, window)

    # --- Source shares of every channel that can feed the DI ---------------------------
    specs = solver.channels()
    sources = {s: channel_source(s, grid) for s in specs}

    # --- Weights: how strongly the DI amount depends on each channel -------------------
    N0, sens = sensitivities(solver, specs, fd_step)
    channels = [ChannelSource(s, sources[s][0], sources[s][1], np.abs(sens[s])) for s in specs]
    channels.sort(key=lambda c: -c.weight[solver.eoi])

    # --- Route share at every output time: weighted sum of the channel shares ----------
    share = []
    for t in range(len(N0)):
        total = sum(c.weight[t] for c in channels)
        share.append({src: (sum(c.weight[t] * c.share[src] for c in channels) / total
                            if total > 0 else 0.0) for src in SOURCES})

    warnings = list(solver.warnings) + [w for s in specs for w in sources[s][2]]
    if reproduces_main_run:
        # The labels must describe the numbers the main run reported (kinetics.equations)
        main = np.asarray(st.Niso[port_key(st, di)][: NUMTIME + 1], dtype=float)
        main = main[[st.Ntime, NUMTIME]] if len(N0) == 2 else main
        if not np.allclose(N0, main, rtol=MAIN_RUN_RTOL, atol=0.0):
            warnings.append(f"{_label(di)}: the solver gives {N0[solver.eoi]:.6e} atoms at EOI, "
                            f"the main run {main[solver.eoi]:.6e}; labels may not match "
                            "(different decay data folders?)")
    if not specs or N0[solver.eoi] <= 0:
        warnings.append(f"{_label(di)}: not produced in this route; no data sources to label")
    libraries = sorted({c.library for c in channels})
    return Provenance(route_name(st), di, name, solver.times, solver.eoi, channels, share,
                      libraries, warnings, atoms=np.asarray(N0, dtype=float))


def natural_provenance(st, di: Nuclide, solver: str | Solver = "auto",
                       window: Window | None = None, fd_step: float = FD_STEP) -> Provenance:
    """Data sources behind the DI for a natural-element target ('mass 0').

    ISOTOPIA's natural result is N_nat = sum_k a_k N_k: one run per isotope k with
    abundance a_k (files/abundance), every isotope seeing the natural material, i.e.
    density rho_nat * A_k / M_nat (run.natural, kinetics.activities). The density is
    passed explicitly ('rho'), so this holds on any branch, whatever density rule
    enriched targets use by default. Each isotope is rerun as its own single-isotope
    target with that density, labelled with data_provenance, and the
    labels are combined at end of irradiation and end of cooling:

        c_k = a_k N_k / sum_j a_j N_j      (isotope k's share of the DI)
        weight of channel c on isotope k = c_k * s_c     (= dlnN_nat / dlnR_c)

    The sum of the isotope runs is checked against ISOTOPIA's natural total
    (st.Nisonat); a difference above NATURAL_RTOL is a warning.

    Parameters
    ----------
    st : State
        Port state after a natural-target run.
    di, solver, window, fd_step
        As in data_provenance; applied to every isotope run.

    Returns
    -------
    Provenance
        Two times (EOI, end of cooling); `isotopes` holds c_k.
    """
    from .run import run

    # --- Input of each isotope run: the natural input with mass A and the matched density
    rho_nat, M_nat = float(st.rho_target), float(st.molar_mass())
    base = [ln.strip() for ln in st.inline
            if ln.strip() and ln.split()[0] not in ("mass", "rho")]
    eoi_nat = np.asarray(st.Tgrid[: NUMTIME + 1], dtype=float)[[st.Ntime, NUMTIME]]

    # --- Run and label every isotope (an isotope that makes no DI is left out)
    parts: list[tuple[str, float, Provenance]] = []
    warnings: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(1, st.isonum + 1):
            A, ab = int(st.isotope[k]), float(st.abun[k])
            name = f"{nuc(st.Ztarget).strip()}{A}"
            lines = base + [f"mass {A}", f"rho {rho_nat * A / M_nat!r}"]
            sub = run(lines, out=io.StringIO(), outdir=tempfile.mkdtemp(dir=tmp))
            p = data_provenance(sub, di, solver, window, fd_step=fd_step)
            warnings += [f"{name}: {w}" for w in p.warnings if "not produced" not in w]
            if p.atoms.size and p.atoms[p.eoi] > 0:
                parts.append((name, ab, p))

    # --- Each isotope's DI at the two report times, and its share c_k of the total
    def at_report(p: Provenance, x):
        """x at (EOI, end of cooling) of p's own time grid."""
        return np.asarray(x, dtype=float)[[p.eoi, len(p.times) - 1]]

    contrib = {name: ab * at_report(p, p.atoms) for name, ab, p in parts}
    total = sum(contrib.values()) if contrib else np.zeros(2)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = {name: np.where(total > 0, v / total, 0.0) for name, v in contrib.items()}

    # --- Channels of all isotopes, weights scaled by the isotope's share --------------
    channels = [ChannelSource(ch.spec, ch.library, ch.share, c[name] * at_report(p, ch.weight))
                for name, _, p in parts for ch in p.channels]
    channels.sort(key=lambda ch: -ch.weight[0])
    share = []
    for t in range(2):
        wsum = sum(ch.weight[t] for ch in channels)
        share.append({src: (sum(ch.weight[t] * ch.share[src] for ch in channels) / wsum
                            if wsum > 0 else 0.0) for src in SOURCES})

    # --- Check against ISOTOPIA's own natural total -----------------------------------
    natural = np.asarray(st.Nisonat[port_key(st, di)][: NUMTIME + 1], dtype=float)
    natural = natural[[st.Ntime, NUMTIME]]
    if not np.allclose(total, natural, rtol=NATURAL_RTOL, atol=0.0):
        warnings.append(f"{_label(di)}: isotope runs add up to {total[0]:.6e} atoms at EOI, "
                        f"ISOTOPIA's natural run gives {natural[0]:.6e}; labels may not match")
    if not parts:
        warnings.append(f"{_label(di)}: not produced in this route; no data sources to label")
    solver_name = parts[0][2].solver if parts else str(solver)
    return Provenance(route_name(st), di, solver_name, eoi_nat, 0, channels, share,
                      sorted({ch.library for ch in channels}), warnings,
                      atoms=total, isotopes=c)


# =====================================================================================
# 6. Text output and route comparison (fixed wording)
# =====================================================================================

def _shares(share: dict[str, float]) -> str:
    """'IAEA 98% | TENDL 0.3%': whole percent from 1%, one decimal below, under 0.05% left out."""
    return " | ".join(f"{s} {100 * v:.0f}%" if v >= 0.01 else f"{s} {100 * v:.1f}%"
                      for s, v in share.items() if v >= 5e-4) or "none"


def report_provenance(p: Provenance) -> str:
    """Plain-text report: data sources at EOI and after cooling, per channel, and the note."""
    e, end = p.eoi, len(p.times) - 1
    lines = [
        f"Cross-section data behind {_label(p.di)}: {p.route} (solver: {p.solver})",
        f"  Libraries read: {', '.join(p.libraries) or 'none'}",
        f"  At EOI:        {_shares(p.share[e])}",
        f"  After cooling: {_shares(p.share[end])}",
    ]
    if p.isotopes:
        # Natural target: which isotopes make the DI (c_k, see natural_provenance)
        lines += [f"  Isotopes making {_label(p.di)}, at EOI:        "
                  + _shares({k: v[e] for k, v in p.isotopes.items()}),
                  f"  Isotopes making {_label(p.di)}, after cooling: "
                  + _shares({k: v[end] for k, v in p.isotopes.items()})]
    lines += [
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

    The "main" source of a route is the one with the largest share at the chosen time
    ("eoi" or "cooled"). The rules, in order:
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
                "exists (ISOTOPIA 2.23 manual, Section 5.2).")
    if ma == mb:
        return (f"Both routes rest mainly on the same kind of data: {da}. This program "
                "does not check those cross sections against measurements.")
    return (f"{a.route} rests mainly on {da}; {b.route} rests mainly on {db}. Part of the "
            "difference in yield between these routes may come from the different kinds "
            "of data rather than from the routes themselves.")


# =====================================================================================
# 7. Small helpers
# =====================================================================================

def route_name(st) -> str:
    """Route description, e.g. "p + Mo100, 16 -> 12 MeV" (no energies for n and gamma)."""
    target = (f"{nuc(st.Ztarget).strip()}_nat" if getattr(st, "flagnatural", False)
              else st.targetnuclide.strip())
    return (f"{PARSYM[st.k0]} + {target}, {float(st.Ebeam):g} -> {float(st.Eback):g} MeV"
            if st.k0 > 1 else f"{PARSYM[st.k0]} + {target}")


def _label(key) -> str:
    """Tc99_m1 style label for (Z, A, is) or (Z, A, I); total (is = -1) prints as Tc99."""
    z, a, i = key
    return f"{nuc(z).strip()}{a}" + (f"_m{i}" if i > 0 else "")
