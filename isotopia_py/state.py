"""Run state: the Python counterpart of ISOTOPIA 2.23's global variables.

ISOTOPIA keeps everything in global arrays dimensioned (Z, A, isomer, time).
Here those become dictionaries keyed by (Z, A, is) that create zero-filled
entries on first access, so values that ISOTOPIA 2.23 never resets survive from
one isotope run to the next exactly as they do there (this matters for
natural-element targets).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import TextIO

import numpy as np

from .constants import NUMISO, NUMTIME, nuc
from .fortran import S


class IsotopiaError(RuntimeError):
    """A fatal input or data error; ISOTOPIA 2.23 prints a message and stops."""


class MissingCrossSectionError(IsotopiaError):
    """The target has no cross-section library: the run stops, as in ISOTOPIA 2.23.

    Raised only for the target (and each isotope of a natural target), since nothing can
    be calculated without it. Every other missing cross section is a warning and the run
    goes on: residual products and xsfile files (data.missing_xs), layers
    (run.layer_production), and nuclides hit only by double hitting
    (daughters.classify_no_data).
    """


class TimeArrays(dict):
    """Per-nuclide time series, zero until first written (single precision, as in ISOTOPIA 2.23)."""

    def __missing__(self, key):
        value = np.zeros(NUMTIME + 1, dtype=np.float32)
        self[key] = value
        return value


class Defaulted(dict):
    """A dict that returns (and stores) a default for missing keys."""

    def __init__(self, default):
        super().__init__()
        self._default = default

    def __missing__(self, key):
        value = self._default() if callable(self._default) else self._default
        self[key] = value
        return value

    def reset(self):
        self.clear()


@dataclass
class Layer:
    """One layer of the stack other than the target, e.g. a capsule wall (not in ISOTOPIA 2.23).

    Given with the keyword 'layer'; the energies are filled in by rates.setup_stopping.
    The target itself is not a Layer: State.target_layer holds its number in the stack.
    """

    number: int               # position along the beam: the beam crosses layer 1 first
    Z: int                    # atomic number of the layer's element; 0 for an alloy
    thickness: float          # cm
    rho: float = -1.0         # density, g/cm3; -1 = constants.RHOTABLE (25 degC), or alloys.csv
    mass: float = 0.0         # atomic mass used for atoms per cm3, g/mol (CIAAW atomic weight;
                              # for an alloy the mean mass per atom from alloys.csv)
    alloy: str = ""           # alloy name from srim_tables/alloys.csv (e.g. 'SS316'); '' = element
    E_in: float = 0.0         # mean energy entering the layer, MeV
    E_out: float = 0.0        # mean energy leaving the layer, MeV; 0 = the beam stops in it
    reach: float = 0.0        # depth at which the beam stops in the layer, cm (0 if it crosses)
    reached: bool = True      # False if the beam stopped before this layer

    @property
    def material(self) -> str:
        """Name of the layer's material: the alloy name or the element symbol."""
        return self.alloy or nuc(self.Z).strip()


@dataclass
class State:
    out: TextIO = field(default_factory=lambda: sys.stdout)
    outdir: str = "."

    # Input lines
    inline: list[str] = field(default_factory=list)

    # Paths and run info
    path: str = ""
    crosspath: str = ""
    libname: str = "iaea.2026"
    date: str = ""
    user: str = "Unknown User"
    source: str = "ISOTOPIA"
    oformat: str = "YANDF-0.4"

    # Natural element / isotope counter
    iso: int = 1
    isonum: int = 1
    isotope: list[int] = field(default_factory=lambda: [0] * (NUMISO + 1))
    abun: list = field(default_factory=lambda: [S(0)] * (NUMISO + 1))
    natstring: list[str] = field(default_factory=lambda: ["    "] * (NUMISO + 1))

    # Main input
    flagnatural: bool = False
    flagdecay: bool = True
    # Not in ISOTOPIA 2.23: hit products too (keyword 'hits'). The input deck turns it on by
    # default for every run (off with fortran_defaults); a State built by hand stays single-hit.
    flaghits: bool = False
    hits_report: dict | None = None       # double hitting: missing cross sections, warnings
    flagcross: bool = False
    flagZAoutput: bool = False
    flagselfshield: bool = True
    ptype0: str = " "
    Starget: str = "  "
    Ztarget: int = 0
    Atarget: int = -1
    k0: int = 0
    Zdepth: int = 10
    Adepth: int = 20
    xsfile: dict = field(default_factory=dict)
    plot: str = ""                        # not in ISOTOPIA 2.23: desired isotope for the figures
    plot_off: bool = False                # not in ISOTOPIA 2.23: 'plot none', no figures

    # Files
    nuclide: str = ""
    targetnuclide: str = ""
    decaypath: str = ""
    xspath: str = ""

    # Irradiation input
    Ebeam: np.float32 = S(-1)
    Eback: np.float32 = S(-1)
    Ibeam_input: np.float32 = S(1)
    Ibeam: np.float32 = S(0)
    Area: np.float32 = S(1)
    thickness: np.float32 = S(0.05)
    fgamma: np.float32 = S(0.3)
    rho_target: np.float32 = S(-1)
    # Not in the Fortran: enriched-target density scaling (run._enriched_density);
    # rho_natural is the tabulated natural density, M_natural the abundance-weighted
    # mass number [g/mol]; both stay -1 when the density was not scaled
    rho_natural: np.float32 = S(-1)
    M_natural: np.float32 = S(-1)
    targetmass: np.float32 = S(0)
    targetmass_input: np.float32 = S(-1)
    fluxtotal: np.float32 = S(1e14)

    # Stopping power and thickness input (not in ISOTOPIA 2.23; see rates.setup_stopping)
    fortran_defaults: bool = False        # use ISOTOPIA 2.23's density table and Bethe-Bloch
    # Not in ISOTOPIA 2.23: set by run.layer_production for the elements of an alloy layer. The
    # target element sits in this alloy: (name, density [g/cm3], mean mass per atom [u]); the
    # beam's stopping power is the alloy's, from its SRIM table (rates._setup_target)
    medium: tuple = ()
    stopping: str = ""                    # keyword 'stopping': "srim", "bethe" or "" (default)
    stopping_model: str = "bethe"         # model actually used: "srim" or "bethe"
    thickness_given: bool = False         # 'thickness' was given in the input
    Amolar: np.float32 = S(0)             # molar mass for atoms per cm3 [g/mol]; 0 = use Atarget
    range_table: object = None            # energyloss.RangeTable of the target, or None

    # Layers in front of and behind the target (not in ISOTOPIA 2.23; keyword 'layer')
    layers: list[Layer] = field(default_factory=list)   # capsule layers, in input order
    target_layer: int = 0                 # number of the layer that is the target (0: no layers)
    Ebeam_incident: np.float32 = S(-1)    # beam energy before the front layers [MeV]
    beam_stops: bool = False              # the beam stops inside the target

    timeunit: str = "h"
    radiounit: str = "bq"
    yieldunit: str = "g"
    currentunit: str = "ma"
    Tirrad: list[int] = field(default_factory=lambda: [0] * 6)   # index 1..5
    unitTirrad: list[str] = field(default_factory=lambda: [" "] * 6)
    Tcool: list[int] = field(default_factory=lambda: [0] * 6)
    unitTcool: list[str] = field(default_factory=lambda: [" "] * 6)

    # Conversion
    rstr: str = "Bq"
    ystr: str = "g"
    tstr: str = "h"
    cstr: str = "mA"
    rfac: np.float32 = S(1)
    mfac: np.float32 = S(1)
    tfac: np.float32 = S(1)
    cfac: np.float32 = S(1)

    # Reaction initialisation
    Tir: np.float32 = S(0)
    Tco: np.float32 = S(0)
    Zcomp: int = 0
    Acomp: int = 0

    # Decay data, keyed (Z, A, is)
    Thalf: Defaulted = field(default_factory=lambda: Defaulted(S(1.0e30)))
    lam: Defaulted = field(default_factory=lambda: Defaulted(S(0)))
    rtyp: Defaulted = field(default_factory=lambda: Defaulted(0))
    Td: Defaulted = field(default_factory=lambda: Defaulted(lambda: [0] * 6))

    # Cross sections (data.crosssections), 1-based arrays with zero padding
    Ein: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    xsrp: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    Enon: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    xsnon: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    Etot: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    xstot: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    Nenrp: int = 0
    Nennon: int = 0
    Nentot: int = 0
    rpexist: Defaulted = field(default_factory=lambda: Defaulted(False))
    Nisomer: Defaulted = field(default_factory=lambda: Defaulted(-1))   # keyed (Z, A)
    residual_listing: dict = field(default_factory=dict)
    # Not in ISOTOPIA 2.23: the user library user.libs/ (crosspath y; '' = not used), read
    # before the default library, and the tables taken from it (xslibrary.py)
    userpath: str = ""
    user_tables: dict = field(default_factory=dict)
    # Not in ISOTOPIA 2.23: region and weights for the target's price / obtainability
    # (keywords region, wobtain, wprice; economics.py). economics_given: any of them in the input
    region: str = "us"
    w_obtain: float = 0.0
    w_price: float = 0.0
    economics_given: bool = False
    economic_weight: float = 1.0
    missing_xs: list = field(default_factory=list)   # warnings from data.missing_xs

    # Reaction rates
    Leff: np.float32 = S(0)
    V_target: np.float32 = S(0)
    M_target: np.float32 = S(0)
    projnum: np.float32 = S(0)
    heat: np.float32 = S(0)
    Eaverage: np.float32 = S(0)
    selfshield_av: np.float32 = S(1)
    reaction_rate: Defaulted = field(default_factory=lambda: Defaulted(S(0)))
    sacs: Defaulted = field(default_factory=lambda: Defaulted(S(0)))

    # Production
    N_0: np.float32 = S(0)
    N_0_nat: np.float32 = S(0)
    Ntime: int = NUMTIME // 2
    Tgrid: np.ndarray = field(default_factory=lambda: np.zeros(NUMTIME + 1, dtype=np.float32))
    Yexist: Defaulted = field(default_factory=lambda: Defaulted(False))
    Ynatexist: Defaulted = field(default_factory=lambda: Defaulted(False))
    Tmax: Defaulted = field(default_factory=lambda: Defaulted(S(0)))
    Tmaxactivity: Defaulted = field(default_factory=lambda: Defaulted(0))
    Tp: Defaulted = field(default_factory=lambda: Defaulted(lambda: [0] * 6))
    Niso: TimeArrays = field(default_factory=TimeArrays)
    Nisorel: TimeArrays = field(default_factory=TimeArrays)
    Nisotot: TimeArrays = field(default_factory=TimeArrays)          # keyed Z
    activity: TimeArrays = field(default_factory=TimeArrays)
    specactivity: TimeArrays = field(default_factory=TimeArrays)
    yld: TimeArrays = field(default_factory=TimeArrays)
    Nisonat: TimeArrays = field(default_factory=TimeArrays)
    Nisorelnat: TimeArrays = field(default_factory=TimeArrays)
    Nisototnat: TimeArrays = field(default_factory=TimeArrays)       # keyed Z
    Nelrel: TimeArrays = field(default_factory=TimeArrays)           # keyed Z
    activitynat: TimeArrays = field(default_factory=TimeArrays)
    specactivitynat: TimeArrays = field(default_factory=TimeArrays)
    yieldnat: TimeArrays = field(default_factory=TimeArrays)
    reaction_ratenat: Defaulted = field(default_factory=lambda: Defaulted(S(0)))

    def write(self, line: str = "") -> None:
        """Write one record to standard output (Fortran unit *)."""
        self.out.write(line + "\n")

    def molar_mass(self) -> np.float32:
        """Molar mass used to count atoms per cm3 and target atoms [g/mol].

        ISOTOPIA 2.23 uses the mass number of the isotope being run (manual Eq. 4.9).
        rates.setup_stopping keeps that for ISOTOPIA's own configuration and sets the abundance-weighted mass number for a
        natural target otherwise, so that all its isotopes share one material.
        """
        return self.Amolar if self.Amolar > 0 else S(self.Atarget)
