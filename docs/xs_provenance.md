# Cross-section data sources behind a result (`xs_provenance.py`)

Extension 6 (Abby). Not in ISOTOPIA 2.23. This is the standard output of Extension 6. It
labels, for one route and one desired isotope (DI), which kind of cross-section data the
result rests on. It gives **no uncertainty value**. Anyone reading a result can see
whether it comes from evaluated measurements or from a model calculation.

**Why labels and not numbers.** A numerical propagation was implemented first (sandwich
rule plus sensitivities, still in the git history, e.g. commit `653a6d8`). It was removed because most
channels are TENDL-only. TENDL files carry no uncertainty, and the published
charged-particle model uncertainty is not documented per channel. Any number for those
channels would have to be chosen by us. The IAEA files do give an uncertainty, but using
it for some channels and none for others would make routes look more different than the
data support.

## Quick start

```python
from isotopia_py.run import run
from isotopia_py.xs_provenance import data_provenance, report_provenance, compare_provenance

st = run(input_lines, out=out, outdir=outdir)            # the normal port run
p = data_provenance(st, (43, 99, 1))                    # Tc-99m; labels what the run reported
print(report_provenance(p))
print(compare_provenance(p_route_a, p_route_b))         # fixed sentence for two routes
```

`python3 scripts/xs_provenance_example.py [--solver auto|port|matrix|hits]` runs p + Mo-100 →
Tc-99m at 16→12 MeV and at 70→50 MeV.

## The four labels

| Label | What it means | How it is recognised (from the file, never its name) |
|---|---|---|
| IAEA | IAEA recommended cross section: Padé fit to selected, corrected measurements, no nuclear model (about 150 medical reactions) | 3-column file (`E xs dxs`), energy points where dxs > 0 |
| IAEA-extended | Same file outside the evaluated energy range: TENDL scaled to meet the IAEA curve at its first or last point (ISOTOPIA 2.23 manual, Section 5.2) | same file, points where dxs = 0 |
| TENDL | TENDL nuclear-model (TALYS) calculation | 2-column file (`E xs`) |
| user | A file given with the `xsfile` keyword, or the user's own copy of a table in `user.libs/` (`crosspath y`) | the keyword, or `xslibrary.resolve` finding the copy, exactly as the run does |

ISOTOPIA prefers the IAEA evaluation wherever one exists. The ISOTOPIA 2.23 manual says that a global
library is not always the best description of an individual channel (Section 5.2), and
that the IAEA database remains indispensable for the channels it covers (Section 8). The
labels say where the data come from. They do not say how far any cross section may be off.

## How the shares are computed

1. **Channels.** A solver lists every channel whose product is the DI or can decay or
   react into it. The default, `"auto"`, picks the solver whose numbers the main run
   reports. Since the team made double hitting the default (pull request #7), that is
   `"hits"`: the matrix solver with every product inside the run's own Z/A window hit
   too (`daughters.port_window`). If the input says `hits n`, it is `"port"`: the port's
   single-hit equations. You can also ask for `"port"`, `"matrix"` (matrix solver, target
   reactions only) or `"hits"` with your own `daughters.Window`. With `"auto"`, the
   module checks that its DI amount equals the main run's at every output time, and
   warns if not (the labels would then describe a different number).
2. **One channel.** The rate is a sum over the energy grid, R = scale · Σ w_k σ_k
   (ISOTOPIA 2.23 manual, Eq. 4.20; Eq. 4.11 for neutrons and photons). Each term is credited to the source
   of its energy point. The output is the share of the channel's rate per source, over the
   beam energies actually used.
3. **The route.** Channels are weighted by |s_c|, with s_c = ∂ln N / ∂ln R_c (the % change
   of the DI amount per % change of that rate). The weights come from finite differences
   through the solver. For a channel that makes the DI directly, s_c is close to its
   fraction of the DI atoms. Shares are given at end of irradiation and after cooling,
   because decay feeding (e.g. Mo-99 → Tc-99m) matters more after cooling.

## Natural-element targets (`mass 0`)

ISOTOPIA's natural result is the abundance-weighted sum of one run per isotope, every
isotope seeing the natural material (ISOTOPIA 2.23 manual, Section 5; `run.natural`, `kinetics.activities`).
Each isotope run is therefore given that density explicitly, rho_nat × A / M_nat, so the
labelling does not depend on the default density rule for enriched targets.

`data_provenance` sees `mass 0` and calls `natural_provenance`, which:

1. reruns each isotope of the element as its own target (`mass A`,
   `rho = rho_nat × A / M_nat`, the rest of the input unchanged);
2. labels each isotope run as above;
3. gives isotope k the share c_k = a_k N_k / Σ_j a_j N_j of the DI (a_k abundance,
   N_k DI atoms), and each of its channels the weight c_k × s_c, which is the sensitivity of
   the natural DI amount to that rate;
4. checks that Σ_k a_k N_k equals ISOTOPIA's natural total (`Nisonat`) to 10⁻⁵ and warns
   otherwise.

The report adds one line per time with each isotope's share of the DI. Cost: one extra run
plus labelling per isotope, 2.4 s for natural Mo (seven isotopes).

Example, p + natural Mo, 20 MeV, 0.05 cm, 1 mA, 1 d irradiation and cooling: the isotope runs
add up to ISOTOPIA's natural Tc-99m to 4 × 10⁻⁷. Mo-100 makes 99.7% of the Tc-99m (IAEA data),
Mo-98 0.3% (Mo-98 → Tc-99m, TENDL only).

## Comparison sentences (fixed rules)

The main source of a route is the one with the largest share. The rules are applied in order:

| Situation | Sentence |
|---|---|
| a route does not make the DI | says so, no comparison |
| both mainly IAEA | both rest mainly on IAEA recommended data, which ISOTOPIA prefers where it exists |
| same main source otherwise | both rest mainly on the same kind of data; not checked against measurements here |
| different main sources | names both; part of the yield difference may come from the kinds of data rather than the routes |

The same data situation always gives the same words.

## How this ages with a new library

Nothing about the library is written into the code. The labels are read from the installed
files at run time: the `library:` header line, the number of columns, and where dxs > 0. With
a new TENDL or IAEA release, a channel that gains an IAEA evaluation (or a wider evaluated
range) is relabelled automatically. Every report prints the `library:` lines it read, so a
result can always be traced to its library version. The tests derive their expectations
from the library files too, so they keep passing after an update.

## Assumptions and limitations

- The IAEA evaluated range is taken as the points where the file gives dxs > 0. This relies
  on ISOTOPIA writing dxs = 0 for its TENDL extension (ISOTOPIA 2.23 manual, Section 5.3 example file).
- Only residual-production cross sections are labelled. The burnup (non-elastic) cross
  section and decay data are not.
- The weights come from rerunning the solver once per channel and direction. The matrix
  solvers are evaluated only at end of irradiation and end of cooling, which changes no
  number (the matrix exponential is exact at any time) and keeps labelling cheap: about
  0.2 s per route for p + Mo-100 with double hitting, less than the main run (0.3 s). The `"port"` solver reruns on a copy of the State, so the main
  run's results are never changed.
- Weights are a linear measure. They describe how much the DI depends on each channel near
  the computed result, not what happens for large changes.
- The output always ends with the note: *The DI yield depends directly on these cross
  sections. If better cross-section data exist for your application, supply them with the
  xsfile keyword or in user.libs/ (crosspath y) and rerun.*

## Files

- `isotopia_py/xs_provenance.py`: the module (self-contained).
- `tests/test_xs_provenance.py`: 23 tests (made-up files for the rules; p + Mo-100 on the
  real library, with expectations read from the library files).
- `scripts/xs_provenance_example.py`: p + Mo-100 → Tc-99m at two energy windows.
- `scripts/survey_xs_sources.py`: CSV of which library files are IAEA evaluations, and over
  which energies.

No module outside Extension 6 was edited. The module reads, without changing them,
`daughters.rate_grid`, `check_rate_grid`, `hit_reactions`, `_residual_files`, `port_window`,
`kinetics._equations`, `irradiation`, `matrix` and `decaylib`.
