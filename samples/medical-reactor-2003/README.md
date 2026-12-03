# Reactor benchmarks from IAEA-TECDOC-1340

`medical_reactor.pdf` is an operational production manual rather than a
tabulated evaluated-yield database. This suite therefore includes only recipes
that state a target mass, thermal neutron flux, irradiation time, and measured
or expected activity: natural KBr to Br-82, natural chromium to Cr-51, and
Au-197 to Au-198.

The KBr input converts the reported 93 mg KBr capsule to 62.3 mg elemental
bromine. The targets are treated as thin (`selfshield n`) because the report
does not specify the active powder geometry needed to calculate attenuation.
The activity to compare is the last one in the product's `.act` file, which includes
the stated cooling time.

Run a case with the Python port:

```bash
mkdir -p runs/medical/n-Au197-Au198
python -m isotopia_py samples/medical-reactor-2003/n-Au197-Au198/isotopia.inp -o runs/medical/n-Au197-Au198 --fortran-defaults
```

Run this from the repository folder. `--fortran-defaults` uses the original ISOTOPIA
settings (its density table and Bethe-Bloch stopping power, no double hitting); leave it
out for the port's own defaults. The cases and the TECDOC values are listed in
`cases.tsv`.

ISOTOPIA uses its built-in HFR neutron spectrum, with `fluxtotal` set equal to
the reported thermal-flux value. This is an approximation: the report supplies
only a thermal-flux scalar, not the full neutron spectrum, so `fluxtotal` is not
strictly the same physical quantity. Epithermal contributions, target geometry,
and reactor-position corrections are also unavailable. Ratios are consequently
useful operational comparisons, not strict nuclear-data regressions. The Cr-51
report value is a lower bound (`>30 GBq`), so its reported ratio should be read
as an upper bound.

Other entries in the manual either give a yield range, a figure only, a
fission-product process, or omit enough irradiation/source detail that a single
ISOTOPIA ratio would be misleading.
