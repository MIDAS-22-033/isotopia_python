# Proton yield benchmarks from IAEA-TECDOC-1211

These are ISOTOPIA inputs for every proton route in Chapter 5 of
`medical_proton.pdf` for which the report tabulates a physical yield.  Each
case uses the highest endpoint in its corresponding table and `Eback 1.e-6`.
This represents the report's integral yield: the beam slows from the listed
endpoint to below the reaction threshold.  It is not a chosen production
window.

The table's physical yield is in GBq/C.  Compare it with ISOTOPIA's
`Initial production rate [GBq/(mA.h)]`, divided by 3.6, since 1 mAh = 3.6 C.
`cases.tsv` records the report table, product, endpoint, and (where
unambiguous) the tabulated endpoint value.  Run a case with the Python port,
writing its files outside the source directories:

```bash
mkdir -p runs/medical/p-Zn067-Ga067
python -m isotopia_py samples/medical-proton-2001/p-Zn067-Ga067/isotopia.inp -o runs/medical/p-Zn067-Ga067 --fortran-defaults
```

Run this from the repository folder. `--fortran-defaults` uses the original ISOTOPIA
settings (its density table and Bethe-Bloch stopping power, no double hitting); leave it
out for the port's own defaults. The cases and the TECDOC values are listed in
`cases.tsv`.

The comparison is a data-library benchmark, not an exact regression test:
the 2001 values use the report's recommended cross sections, Ziegler stopping
powers, and then-current decay data, whereas ISOTOPIA uses its current medical
and TENDL libraries.  Do not compare the reported `A1` or `A2` columns to the
initial-yield line.  Those are the 1-hour and saturation activities at 1 uA.

Table 5.1.13b provides two incompatible fitted evaluations, so its reference
cell is intentionally labelled rather than given a single value. The report
discusses `Rb(p,xn)Sr-82` but provides no recommended yield table, so it is
not a benchmark case here.
