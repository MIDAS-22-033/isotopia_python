"""Market price and supply-obtainability indices for target elements.

Reads ``element_economics.csv`` (exported from the "Pysotopia indices" sheet of
Element_Prices_per_Gram_USD.xlsx). Rows are keyed like the rest of isotopia_py:
``(Z, A, isomer)``, with ``A = 0, isomer = -1`` for the natural element and
explicit rows for isotopes whose price differs a lot from the element's: hydrogen
(H-1 at the natural price, deuterium, tritium), enriched stable targets (He-3, Li-6/7,
B-10/11, C-13, N-15, O-17/18, Ca-44/48, Ni-64, Zn-68, Mo-98/100, Te-124/130, Yb-176, ...)
and radionuclides (Tc-99m, Mo-99, I-131, Ra-226, U-235, U-233, Pu-239/242/244, Cf-249/252, ...).

For each region (``"us"``, ``"eu"``, ``"cn"``) a row gives:

* ``price_usd_per_g``  average market price, US dollars per gram
* ``price_year``       year the price applies to
* ``price_regional``   False when no regional price exists and the U.S. value is used
* ``price_index``      0-1, log scale within that region (0 = cheapest, 1 = most valuable)
* ``price_index_common`` 0-1, one log scale shared by all three regions
* ``obtainability``    0-1, 0 = easiest to obtain in that region, 1 = hardest
                       (None if the element is not ranked). It is the region's import
                       reliance / 100 and nothing else: where the imports come from is not
                       considered (U.S.: USGS MCS 2026; Europe: EU CRM study 2023; China:
                       estimated from USGS production and UN Comtrade trade)

and where those numbers come from (printed with rankings, see ``describe``):

* ``form``                the form that is priced (e.g. carbon "As anthracite coal")
* ``price_market``        whose market the price is ("United States", "No Europe price ...")
* ``price_source``        the publication the price was taken from
* ``import_reliance_pct`` import reliance used for the obtainability (%)
* ``supply_basis``        commodity the import reliance refers to (e.g. "Coal (assumed domestic)")
* ``obtainability_source`` the publication the import reliance was taken from

``weight_factor`` turns obtainability and price into a weight on a produced mass:
``(1 - w_obtain * obtainability) * (1 - w_price * price_index)``, with user weights in [0, 1].

The data file is ``isotopia_py/data/element_economics.csv`` in this repository (no
environment variable can point elsewhere); ``load(path)`` reads another copy only when a
caller passes its path.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

REGIONS = ("us", "eu", "cn")
DEFAULT_REGION = "us"
REGION_NAMES = {"us": "United States", "eu": "Europe (EU-27)", "cn": "China"}
_DEFAULT = Path(__file__).resolve().parent / "data" / "element_economics.csv"


@dataclass(frozen=True)
class Economics:
    """Price and obtainability of one target in one region."""

    Z: int
    A: int
    isomer: int
    symbol: str
    region: str
    price_usd_per_g: Optional[float]
    price_year: str
    price_regional: bool
    price_index: Optional[float]
    price_index_common: Optional[float]
    obtainability: Optional[float]
    exact: bool  # False when an isotope wasn't listed and the natural-element row was used
    form: str = ""
    price_market: str = ""
    price_source: str = ""
    import_reliance_pct: Optional[float] = None
    supply_basis: str = ""
    obtainability_source: str = ""

    def cost_usd(self, mass_g: float) -> Optional[float]:
        """Material cost of ``mass_g`` grams at this price (None if unpriced)."""
        return None if self.price_usd_per_g is None else self.price_usd_per_g * mass_g

    def describe(self, name: str | None = None) -> str:
        """Short note on the price and obtainability used for this target and their sources."""
        who = name or self.symbol
        region = REGION_NAMES[self.region]
        if self.price_usd_per_g is None:
            price = "Price: none (not traded), price factor not applied"
        else:
            form = self.form if self.form and "see notes" not in self.form else "element / compound"
            if form[:3].lower() == "as ":
                form = form[3:]
            price = (f"Price: {self.price_usd_per_g:.4g} USD/g, assumed form: {form} "
                     f"({self.price_year}; {self.price_market or region}); index {self.price_index:.3f}; "
                     f"source: {self.price_source or 'not given'}")
            if not self.exact:
                price += " (no isotope-specific price: natural-element price, enrichment cost not included)"
        if self.obtainability is None:
            obt = f"Obtainability: not ranked for {region} (no import-reliance data), factor not applied"
        else:
            obt = (f"Obtainability: {self.obtainability:.3f} = {self.import_reliance_pct:g}% import reliance "
                   f"(supply basis: {self.supply_basis or self.symbol}); "
                   f"source: {self.obtainability_source or 'not given'}")
        return f"{who} [{region}]\n    {price}.\n    {obt}."

    def weight_factor(self, w_obtain: float = 0.0, w_price: float = 0.0) -> float:
        """Weight in [0, 1] on a produced mass: (1 - w_obtain * O) * (1 - w_price * P).

        O = obtainability (0 most, 1 least obtainable), P = price index (0 cheapest,
        1 most expensive). A missing value is not penalised (factor 1 for that term).
        """
        return weight_factor(self.obtainability, self.price_index, w_obtain, w_price)


def weight_factor(obtainability: Optional[float], price_index: Optional[float],
                  w_obtain: float = 0.0, w_price: float = 0.0) -> float:
    """(1 - w_obtain * obtainability) * (1 - w_price * price_index); None terms count as 0.

    ``w_obtain`` and ``w_price`` (each 0-1) say how much obtainability and price matter:
    0 ignores that factor; 1 lets the least obtainable (or most expensive) target score 0.
    """
    for w in (w_obtain, w_price):
        if not 0.0 <= w <= 1.0:
            raise ValueError(f"weights must be between 0 and 1, got {w}")
    o = obtainability or 0.0
    p = price_index or 0.0
    return (1.0 - w_obtain * o) * (1.0 - w_price * p)


def _num(s: str) -> Optional[float]:
    return None if s in ("", None) else float(s)


def _path(path: Optional[str | os.PathLike]) -> Path:
    return Path(path) if path is not None else _DEFAULT


@lru_cache(maxsize=4)
def load(path: Optional[str] = None) -> dict[tuple[int, int, int], dict]:
    """Read the CSV into ``{(Z, A, isomer): row}``. Cached per path."""
    table: dict[tuple[int, int, int], dict] = {}
    with open(_path(path), newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (int(row["z"]), int(row["a"]), int(row["isomer"]))
            table.setdefault(key, row)  # first row wins (element row before isotope rows)
    return table


def lookup(Z: int, A: int = 0, isomer: int = -1, region: str = DEFAULT_REGION,
           path: Optional[str] = None) -> Economics:
    """Price and obtainability for target ``(Z, A, isomer)`` in ``region``.

    ``A = 0`` (or an isotope without its own row) returns the natural element.
    Raises KeyError if the element is not in the table.
    """
    region = region.lower()
    if region not in REGIONS:
        raise ValueError(f"region must be one of {REGIONS}, got {region!r}")
    table = load(None if path is None else str(path))
    exact = True
    row = table.get((Z, A, isomer)) or (table.get((Z, A, 0)) if isomer == -1 and A else None)
    if row is None:
        row = table.get((Z, 0, -1))
        exact = A == 0
        if row is None:
            raise KeyError(f"no economics data for Z={Z}")
    r = region
    return Economics(
        Z=Z, A=A, isomer=isomer, symbol=row["symbol"], region=r,
        price_usd_per_g=_num(row[f"price_usd_per_g_{r}"]),
        price_year=row[f"price_year_{r}"],
        price_regional=row[f"price_regional_{r}"] == "True",
        price_index=_num(row[f"price_index_{r}"]),
        price_index_common=_num(row[f"price_index_common_{r}"]),
        obtainability=_num(row[f"obtainability_{r}"]),
        exact=exact,
        form=row.get(f"form_{r}") or row.get("form_us") or "",
        price_market=row.get(f"price_market_{r}", ""),
        price_source=row.get(f"price_source_{r}", ""),
        import_reliance_pct=_num(row.get(f"import_reliance_pct_{r}", "")),
        supply_basis=row.get(f"supply_basis_{r}", ""),
        obtainability_source=row.get(f"obtainability_source_{r}", ""),
    )


def for_state(st, region: str = DEFAULT_REGION, path: Optional[str] = None) -> Economics:
    """Economics of the target of a run ``State`` (natural element if Atarget <= 0)."""
    A = st.Atarget if st.Atarget and st.Atarget > 0 else 0
    return lookup(st.Ztarget, A, -1 if A == 0 else 0, region, path)
