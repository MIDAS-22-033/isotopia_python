"""Make SRIM stopping tables for ISOTOPIA projectiles in the alloys of srim_tables/alloys.csv.

Usage:  python scripts/srim/make_alloy_tables.py <particle> "<SRIM folder>/SR Module" <output folder> [alloy ...]
        particle = p, d, t, h (helium-3) or a: ISOTOPIA's symbols (isotopia_py.constants.PARSYM)
        alloy ...  optional alloy names from alloys.csv (default: all)

Writes <output folder>/<particle>/<particle>_in_<alloy>.txt (e.g. p/p_in_SS316.txt) and the
exact SRIM input used, <particle>/inputs/<particle>_in_<alloy>.SR.IN.

Inputs, all from isotopia_py/srim_tables/:
  alloys.csv             density (g/cm3) and phase of each alloy
  alloy_composition.csv  atom fraction and atomic mass (u) of each element; the atom fractions
                         are the PNNL-15870 weight fractions converted with the CIAAW atomic
                         weights of element_data.csv: x_i = (w_i/M_i) / sum_j (w_j/M_j)
SRIM settings as for the element tables (make_tables.py): ion Z and mass from ISOTOPIA's PARZ
and PARMASS (isotopia_py.constants), units eV/(1E15 atoms/cm2) (code 7), 1 keV to
250 MeV. Compound correction 1 = none: SRIM adds the element stoppings by Bragg's rule, which
is SRIM's own treatment of metal alloys (its compound corrections are for bonded compounds).

An alloy SR Module gives no table for (for example one with more elements than SRIM accepts:
TRIM takes up to 12 per layer) is reported at the end; the other alloys are still made.
"""
import csv
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

# ---- ISOTOPIA projectiles (isotopia_py.constants PARSYM, PARZ, PARMASS): symbol -> (Z, mass in u)
ION = {
    "p": (1, "1.00782495281"),
    "d": (1, "2.01410195518"),
    "t": (1, "3.01604916211"),
    "h": (2, "3.01602879487"),     # helium-3
    "a": (2, "4.00260293529"),
}
EMIN_KEV, EMAX_KEV, UNITS = 1, 250000, 7
TABLES = Path(__file__).resolve().parents[2] / "isotopia_py" / "srim_tables"

par, SRDIR, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
ion_z, ion_mass = ION[par]
(OUT / par / "inputs").mkdir(parents=True, exist_ok=True)

# ---- alloy definitions ----------------------------------------------------------------------
def read(name):
    with open(TABLES / name, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))

alloys = {r["alloy"]: r for r in read("alloys.csv")}
elements = defaultdict(list)
for r in read("alloy_composition.csv"):
    elements[r["alloy"]].append(r)
ONLY = sys.argv[4:] or list(alloys)
assert all(a in alloys for a in ONLY), "alloy not in alloys.csv"

# ---- one SR Module run per alloy ------------------------------------------------------------
failed = []
for name in ONLY:
    a, parts = alloys[name], elements[name]
    gas = 1 if a["srim_phase"] == "gas" else 0
    fname = f"{par}_in_{name}.txt"
    lines = [
        "---Stopping/Range Input Data (Number-format: Period = Decimal Point)",
        "---Output File Name", f'"{fname}"',
        "---Ion(Z), Ion Mass(u)", f"{ion_z}   {ion_mass}",
        "---Target Data: (Solid=0,Gas=1), Density(g/cm3), Compound Corr.", f"{gas}    {a['density_g_cm3']}    1",
        "---Number of Target Elements", f" {len(parts)} ",
        "---Target Elements: (Z), Target name, Stoich, Target Mass(u)",
        *[f'{e["Z"]}   "{e["symbol"]}"   {e["atom_fraction"]}   {e["mass_u"]}' for e in parts],
        "---Output Stopping Units (1-8)", f" {UNITS}",
        "---Ion Energy : E-Min(keV), E-Max(keV)", f" {EMIN_KEV}    {EMAX_KEV}",
    ]
    (SRDIR / "SR.IN").write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))   # SRIM wants CRLF
    (SRDIR / fname).unlink(missing_ok=True)
    cmd = [str(SRDIR / "SRModule.exe")] if os.name == "nt" else ["wine", "SRModule.exe"]  # Windows: native; Linux: Wine
    try:
        subprocess.run(cmd, cwd=SRDIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120, check=False)
    except subprocess.TimeoutExpired:
        pass                                   # reported below as no output
    if not (SRDIR / fname).exists():
        failed.append(f"{name} ({len(parts)} elements)")
        continue
    shutil.move(SRDIR / fname, OUT / par / fname)
    shutil.copy(SRDIR / "SR.IN", OUT / par / "inputs" / f"{par}_in_{name}.SR.IN")

print(f"{len(ONLY) - len(failed)} {par} alloy tables written to {OUT / par}")
if failed:
    sys.exit(f"SR Module produced no table for: {', '.join(failed)}")
