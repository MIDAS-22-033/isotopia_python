# ISOTOPIA in Python

A line-for-line Python port of [ISOTOPIA 2.23](https://github.com/arjankoning1/isotopia),
A.J. Koning's code for predicting radio-isotope production yields. It reads the
same input files and the same data library (`isotopia.libs`) and writes the
same output files, so the two codes can be compared directly. On the 18 sample
cases shipped with ISOTOPIA the output is identical to ISOTOPIA 2.23's, digit for
digit, apart from one file where ISOTOPIA 2.23 itself differs between platforms
(see *Precision* below).

The point of the port is to make the physics easy to change. Each part of the
calculation is one Python function or module, cited to the equations and sections
of the ISOTOPIA 2.23 manual, and the data flows through one `State` object instead
of global arrays.

## Layout

| Module | ISOTOPIA 2.23 manual | What it does |
|---|---|---|
| `isotopia_py/run.py` | Ch. 4; Sec. 6.1 (`mass 0`) | main program and the loop over isotopes of a natural element |
| `isotopia_py/inputdeck.py` | Ch. 3; Sec. 6.1, Table 6.1 | keywords, defaults, checks, unit factors, input echo |
| `isotopia_py/searchinput.py` | – (new) | whether an input file is a run or a search, and the search's settings (see *Running*, item 17) |
| `isotopia_py/data.py` | Ch. 5; Eq. 4.9 | abundances, half-lives and decay modes (ENDF files), cross-section tables |
| `isotopia_py/rates.py` | Sec. 4.2, Eqs. 4.11-4.32 | beam spectrum, Bethe-Bloch stopping power, self-shielding, spectrum-averaged reaction rates |
| `isotopia_py/kinetics.py` | Eq. 4.2, App. A; Sec. 4.3 | target depletion, production, decay and parent feeding on the time grid; activities and yields |
| `isotopia_py/output.py` | Sec. 7.1 | summary table, `.act` files, `elements.out` |
| `isotopia_py/yandf.py` | Sec. 5.3, 7.1 | YANDF `#` header blocks |
| `isotopia_py/constants.py` | Sec. 6.1 (`rho`) | particles, element symbols, default densities (`rhotable`), time units, array sizes |
| `isotopia_py/state.py` | – | the `State` dataclass holding every run variable |
| `isotopia_py/fortran.py` | – | gfortran number formatting, list-directed reads, `locate`/`pol1`, float32 helpers |
| `isotopia_py/compare.py` | Sec. 2.3 | numeric comparison of two output directories |
| `isotopia_py/io.py` | – | readers for `.inp` and `.act` files, for post-processing |
| `isotopia_py/decaylib.py` | – (new) | every decay mode, branching ratio and daughter isomeric state from the same decay files |
| `isotopia_py/matrix.py` | – (new) | general Bateman solver N(t) = exp(Mt) N(0): decay network plus reaction terms |
| `isotopia_py/irradiation.py` | – (new) | irradiation + cooling of a target with the matrix solver, rates taken from a port run |
| `isotopia_py/daughters.py` | Eqs. 4.11, 4.20 (weights) | reactions on products (multiple hits) inside an A/Z window, rates from the target's energy grid and weights |
| `isotopia_py/isotopia_compat.py` | Eq. 4.2 | ISOTOPIA-compatible mode: the port's equations, defects included, as one matrix exponential (for validation) |
| `isotopia_py/srim.py`, `isotopia_py/srim_tables/` | – (new) | SRIM stopping tables for `p`, `d`, `t`, `h` and `a` in the 92 elements from H to U and in the alloys of `alloys.csv` (item 13), converted to MeV/cm; the default stopping power (see items 7, 9 and 13 below) |
| `isotopia_py/energyloss.py` | – (new) | energy loss through a layer: thickness from (E_in, E_out) and exit energy from (E_in, thickness); used for the `thickness` input (see items 8 and 9 below) |
| `isotopia_py/xslibrary.py` | – (new) | user cross sections (`crosspath y`): each table read from `user.libs/` when it has it, else from the default library (see item 14 below) |
| `isotopia_py/run_cache.py` | – (new) | on-disk memoization of runs: a run is saved once and reused for any DI with the same input, data folders and code |
| `scripts/sweep_all_di.py` | – (new) | one run per projectile, library target and beam energy; tables of every product as a DI (full table, best energy per route, best route per DI), and the same `natural_*` tables for natural-abundance targets (`mass 0` runs); `--estimate N` projects run time and disk use |

## Setup

### Python and packages

Python 3.10 or newer (tested with 3.13 and 3.14), with these packages. Install all of them:
the tests use every one, and a missing package is an error, not a skipped test.

| Package | Used by |
|---|---|
| `numpy` | everything: single-precision arithmetic, tables, solvers |
| `scipy` | the matrix solver (`matrix.py`, matrix exponential) and the optimal-route script (step beam: matrix exponential and optimiser) |
| `matplotlib` | figures (`isotopia_py/plots.py`, `scripts/plot_route.py`) |
| `pillow` | the animated decay tree (`decay_tree.gif`); comes with matplotlib |
| `pytest` | the tests |

```bash
python -m pip install numpy scipy matplotlib pillow pytest
```

On Windows use `py -m pip install ...`, so the packages go to the same Python that runs
`py -m pytest`.

### Data

The port needs ISOTOPIA's `files/` folder
(abundances, decay data, neutron and photon spectra) and the cross-section library. It stands
alone: `files/` and `samples/` are part of this repository, and only the library has to be
downloaded into it:

```text
isotopia_python/        # this repository
├── isotopia_py/        # the code, with the SRIM tables in isotopia_py/srim_tables/
├── files/              # ISOTOPIA data: abundance/, decay/, neutron_spectra/, photon_spectra/
├── samples/            # the 21 ISOTOPIA sample cases with ISOTOPIA 2.23 reference outputs (org/)
├── isotopia.libs/      # github.com/arjankoning1/isotopia.libs (about 5 GB, 800 000 files)
└── user.libs/          # your own cross sections, any subset (crosspath y; see its README)
```

`files/` and `samples/` are copied unchanged from the team's ISOTOPIA 2.23 repository,
[MIDAS-22-033/isotopia_midas](https://github.com/MIDAS-22-033/isotopia_midas) (commit
`640f478`), which carries the original ISOTOPIA data and samples by A. J. Koning under the
MIT licence. The sample references (`samples/*/org`) are its fixed ISOTOPIA 2.23 outputs; never
edit them.

Get the library once, from inside this repository (it is in `.gitignore` and is never
committed):

```bash
git clone --depth 1 https://github.com/arjankoning1/isotopia.libs
```

The code looks for the data only inside this repository (`inputdeck.data_directories`,
also used by `decaylib`, and `inputdeck.user_directory`): `files/`, `samples/`,
`isotopia.libs/` and `user.libs/` in the tree above. It
never reads anything outside it: no environment variables for data folders and no folders
next to the repository (ISOTOPIA 2.23's `ISOTOPIA_DIR`, `ISOTOPIA_LIBS` and sibling `isotopia/`
are not used).

Your own cross sections go in `user.libs/`, laid out like `isotopia.libs/`; a run uses them
only with the input line `crosspath y` (item 14 below). The default library is never changed.

`ISOTOPIA_USER="Your Name"` is optional and is written in output headers.

## Running

There is one command and one kind of input file. The file answers one of two questions, and
**which lines it has decides which**:

| You want to know | Put in the file | What happens |
|---|---|---|
| What does this target make? (**run**) | `element` and `mass` | the target is run: every product's activity and yield over time, and figures |
| What is the best way to make this isotope? (**search**) | `want <isotope>`, and **no** `element` or `mass` | every candidate target and beam energy is run and the routes are ranked |

```bash
python -m isotopia_py inputs/run_tc99m.inp -o results > results/isotopia.out   # a run
python -m isotopia_py inputs/search_tc99m.inp -o results                        # a search
```

A run (`inputs/run_tc99m.inp`):

```text
projectile p          # p d t h a (charged), n (reactor neutrons) or g (photons)
element    Mo         # target element
mass       100        # target mass number (0 = the natural element)
Ebeam      16         # beam energy into the target [MeV]
Eback      12         # beam energy out of the back [MeV] (or give thickness instead)
Ibeam      0.1        # beam current [mA]
Tirrad     6 h        # beam on for 6 hours
Tcool      6 h        # then cool for 6 hours
want       Tc99m      # optional: the figures are drawn for this isotope
```

A search (`inputs/search_tc99m.inp`):

```text
want       Tc99m      # the isotope you want
projectile p d        # try protons and deuterons
Ebeam      8 24 step 2  # try beam energies from 8 to 24 MeV in 2 MeV steps
thickness  0.05       # target thickness [cm]
Ibeam      0.1        # beam current [mA]
Tirrad     6 h        # beam on for 6 hours
Tcool      6 h        # then cool for 6 hours
rank       eoc        # best = most Tc-99m at the end of cooling
jobs       4          # runs at the same time
```

One setting per line, `keyword value`, in any case; `#` starts a comment. Isotopes are written
`Cu64`, `Tc99m` (or `Tc99_m1`), `Sb120n` (or `Sb120_m2`).

### Keywords

**Both** (same meaning in a run and a search)

| Keyword | Default | Meaning |
|---|---|---|
| `want` | run: the daughter | The isotope you want. A run draws its figures for it; without `element` and `mass` the file is a search for it. `want none` draws no figures (in a search: none of the ranked routes). `plot` is the older name |
| `projectile` | required | `p` proton, `d` deuteron, `t` triton, `h` helium-3, `a` alpha, `n` reactor neutrons, `g` photons. A search can try several: `projectile p d` |
| `Ebeam` | required (not for `n`) | Beam energy into the target [MeV]. A search takes one energy or a range: `Ebeam 16`, `Ebeam 5 30` (1 MeV steps), `Ebeam 5 30 step 0.5`; without it a search tries 0.001-200 MeV |
| `thickness` | 0.05 cm | Target thickness; the energy out of the back is worked out from it |
| `Ibeam` | 1 mA | Beam current |
| `Tirrad` | `1 d` | How long the beam is on; units y d h m s, combined as `1 d 6 h` |
| `Tcool` | `1 d` | How long the target cools after the beam |
| `fluxtotal` | 1e14 | Neutron flux [cm⁻² s⁻¹], for `n` |
| `crosspath` | `n` | `y`: read your own cross sections in `user.libs/` first |
| `region` | `us` | Region whose prices and import reliance weight the targets: `us`, `eu`, `cn` (see *Weighting by obtainability and price*) |
| `wobtain`, `wprice` | 0 | Weights 0-1 of target obtainability and price; a search ranks routes by mass x (1 - wobtain O)(1 - wprice P) |

**Run only**

| Keyword | Default | Meaning |
|---|---|---|
| `element` | required | Target element, symbol or Z |
| `mass` | required | Target mass number; `0` is the natural element |
| `Eback` | Ebeam − 5 | Beam energy out of the back [MeV]; give this or `thickness`, not both |
| `Area` | 1 cm² | Area the beam hits |
| `rho` | from table | Target density [g/cm³]; needed when the table has none |
| `targetmass` | computed | Fix the target mass directly |
| `layer` | none | Material in the beam before or after the target: `layer 1 Al 0.01`, `layer 2 target` |
| `stopping` | `srim` | How the beam slows down: `srim` or `bethe` |
| `fgamma` | 0.3 | Electron-to-photon conversion, for `g` |
| `selfshield` | `y` | The target shields its own inside (neutrons) |
| `hits` | `y` | Products are hit by the beam too (double hitting); `n` gives ISOTOPIA 2.23's single hits |
| `decay` | `y` | Products decay; `n` only for checking |
| `Zdepth`, `Adepth` | 10, 20 | How far from the target, in Z and A, products are looked for |
| `xsfile` | none | Your own cross-section file for one product |
| `abundance` | natural | A file of isotope fractions for a `mass 0` target |
| `currentunit` | `ma` | `mua`, `ma`, `a` |
| `radiounit` | `bq` | `bq`, `kbq`, `mbq`, `gbq`, `ci`, `kci`, `mci` |
| `yieldunit` (`massunit`) | `g` | `mug`, `mg`, `g`, `kg` |
| `timeunit` | `h` | `s`, `h`, `d` |
| `zaoutput`, `outcross` | `n` | Name output files by Z, A; also write cross sections |
| `user`, `source`, `format` | | Text in output headers |

**Search only**

| Keyword | Default | Meaning |
|---|---|---|
| `rank` | `eoc` | What "best" means: `eoc` most of the isotope at the end of cooling, `eoi` at the end of irradiation, `rate` fastest production at the start |
| `exclude` | none | A file of nuclides (one per line) that rule out a route: as the target, or as a parent that decays into the isotope |
| `radioactive` | `n` | `y`: also try radioactive targets |
| `steps` | none | Optimise a beam whose energy changes in N steps (charged particles) |
| `seed` | 0 | Random seed of the step-beam optimiser |
| `jobs` | 1 | Runs at the same time |

A search tries every target with a mass number within 5 of the isotope's and ranks the routes.
It writes `scan.csv`, `summary.txt` and the figures of every ranked route (`plots/`) into `-o`,
by default `runs/optimal_route/<isotope>/`. The file name in `exclude` is relative
to the input file's folder. A line that belongs to the other kind of file stops with a
message that says so (an `Eback` in a search, a `rank` or an energy range in a run).
`--want <isotope>` on the command line replaces the file's `want` line; `--no-plot` is `want none`.

The search is `scripts/optimal_route_v4_step_beam.py`, which still works on its own with the
same settings as command-line options (`--help`); `python -m isotopia_py` builds that command
line from the input file (`isotopia_py/searchinput.py`) and prints it.

### From Python

A run follows ISOTOPIA 2.23's conventions: input on standard input (or as an argument),
summary on standard output, result files in the current directory (or `-o`). In Python:

```python
from isotopia_py import run
st = run(["projectile p", "element Mo", "mass 100", "Ebeam 16.", "Eback 12.", "Ibeam 0.15"],
         outdir="results")
st.activity[(43, 99, 1)]        # Tc-99m activity [Bq] on the 100-point time grid
st.Tgrid                        # the time grid [s]
st.reaction_rate[(43, 99, 1)]   # reaction constant [s^-1]
```

**Double hitting is on by default** (not in ISOTOPIA 2.23): after the port computes the
reaction rates, the inventories come from the matrix solver with every reaction
product inside ISOTOPIA's own window (`Zdepth`, `Adepth`) hit by the beam too, and
decay through the full decay network. The output files are the same; `isotopia.out`
ends each target with a double-hitting summary, and `missing_cross_sections.txt`
lists the nuclides whose cross sections are missing (see *Matrix solver*). The input
line `hits n` turns it off and gives the port's single-hit results;
`fortran_defaults=True` (used for the comparisons with ISOTOPIA 2.23) turns it off too.
The first run of a target reads several thousand library tables (tens of seconds or
more); later runs in the same process reuse them.

**Missing cross sections are warnings**, except for the target itself. A target (or an
isotope of a natural target) with no cross-section library stops the run
(`state.MissingCrossSectionError`), as in ISOTOPIA 2.23, since nothing can be calculated
without it. Everything else is reported and the run goes on:

- residual cross-section files that should be in the library but are not (an incomplete
  isomer set, or a missing `residual/` directory), and a file given with `xsfile` that
  does not exist (which ISOTOPIA 2.23 skipped silently): an `ISOTOPIA-warning` in
  `isotopia.out` (and on stderr when the output is redirected), also kept in
  `State.missing_xs`. Those products are left out of the results;
- a layer with no cross sections: a warning in the main output in place of that layer's
  production;
- nuclides reached only by double hitting: reported in `missing_cross_sections.txt` (see
  *Matrix solver*).

Residual products the library simply does not list are not made, as in ISOTOPIA 2.23.

### Figures

Every run of the command line draws its figures (`isotopia_py/plots.py`) into the output
directory, next to the `.act` files, after the run (item 16 below). Without a `want` line
they are for the run's **daughter**, the product with the largest activity at the end of
irradiation. A line `want <nuclide>` in the input (e.g. `want Cu64`, `want Tc99m`; `plot` is
its older name), or `--want <nuclide>` on the command line, names the desired isotope instead:

```bash
mkdir -p results
python -m isotopia_py inputs/cu64_optimal.inp -o results > results/isotopia.out
```

The figures of the optimal-route search are described in item 16.
`scripts/plot_route.py` runs an input file and draws the same figures, with `--tmax` to set
the length of the mass scan:

```bash
python scripts/plot_route.py inputs/cu64_optimal.inp Cu64 --out runs/plots/cu64_optimal
```

| File | Shows |
|---|---|
| `mass_vs_irradiation_time.png` | grams of the desired isotope during one long irradiation and its net production rate; the peak, after which more beam time is a net loss (target burnup), and the time to 99 % of the peak |
| `activity.png` | activity of the desired isotope, the largest contributors and the total, over the run's irradiation and cooling |
| `layers.png` | the stack along the beam: layers and target, thicknesses, mean beam energy in and out, where the beam stops |
| `decay_tree.png` | beam reactions and decays from the target to the desired isotope, and its own decay chain, as a branching tree (minor side paths pruned by how much they feed each step). Half-lives under 10 000 years are shown (`t1/2 = ...`); the desired isotope's decay chain ends at nuclides living longer than one day, which are treated as stable. Decay modes use their symbols (α, β⁻, EC/β⁺, IT); nuclides whose total hazard (`hazard.nuclide`, team index: radiological score per decay combined with the element's chemical score) is High (≥ 6.5/10), Very high (≥ 8) or Severe (≥ 9) get an orange, red or dark-red outline and a line with the class and score, marked ☢ for radioactive nuclides and ⚠ for stable ones (a chemical hazard) |
| `decay_tree_scaled.png` | the same tree, each box and its text sized by the number of atoms of its nuclide at the end of irradiation (log scale over 6 decades below the most abundant product; the target is not scaled; all boxes have the same rounded shape) and stating it. A nuclide's amount includes every source, also routes not drawn on the tree |
| `decay_tree.gif` | the scaled tree as an animation, five frames: 5 %, 50 % and 100 % of the irradiation, middle and end of cooling; below it, the desired isotope's mass over the run with a red line at the frame's time |
| `figures_summary.txt` | the numbers behind the figures |

For a product made directly, the peak is at t = ln(λ/R_T)/(λ − R_T), with λ its
decay constant and R_T the target's burnup rate. With accelerator beams R_T is tiny, so
the peak is many half-lives out and very flat: the 99 % time is the practical optimum.
Figures need a single-isotope target.

Nuclides are keyed `(Z, A, isomer)` with isomer `-1` = total, `0` = ground state,
`1` = first isomer, `2` = second.

### Weighting by obtainability and price; choosing the region

Produced masses can be weighted by how easy the target material is to obtain and how much
it costs, in one of three regions:

    weighted mass (score) = mass x (1 - w_obtain * O) x (1 - w_price * P)

The region and the two weights are inputs, given the same way as every other input:

| Input file keyword (`python -m isotopia_py`) | Route search option (`scripts/optimal_route_v4_step_beam.py`) | Meaning |
|---|---|---|
| `region us`, `region eu`, `region cn` | `--region us\|eu\|cn` | region whose prices and import reliance are used: United States (**default** when not given), Europe (EU-27), China |
| `wobtain W` | `--w-obtain W` | weight 0-1 of obtainability O (default 0 = ignored) |
| `wprice W` | `--w-price W` | weight 0-1 of the price index P (default 0 = ignored) |

In an input file:

```text
projectile d
element Ni
mass 64
Ebeam 16.2
region eu
wobtain 0.6
wprice 0.4
```

The end of the main output then gives the target material's price, the form priced, its
obtainability, their sources and the weight (a single run has one target, so every product's
mass is scaled by the same weight). Without any of the three keywords the output is unchanged.

For the route search, which ranks targets:

```bash
python scripts/optimal_route_v4_step_beam.py Cu64 -p p --de 1 --w-obtain 0.6 --w-price 0.4
python scripts/optimal_route_v4_step_beam.py Cu64 -p p --de 1 --region eu --w-obtain 1
```

- **O, obtainability** = the region's import reliance / 100: 0 = all supply is domestic (or the
  region is a net exporter), 1 = entirely imported. Only import reliance counts; where the imports
  come from is not considered. U.S.: USGS Mineral Commodity Summaries 2026 (2025 data; uranium
  EIA 2025). Europe: European Commission, Study on the Critical Raw Materials for the EU 2023.
  China: estimated from USGS 2025 production and UN Comtrade 2025 trade (indicative).
- **P, price index** = the region's price per gram on a log scale within that region: 0 = cheapest,
  1 = most expensive.
- With weight 1, the least obtainable (or most expensive) target scores 0; with weight 0 the
  factor is ignored, so the two weights say whether price or obtainability matters more.
  A target with no value (not traded, or not ranked) is not penalised for it, and this is stated.
- `summary.txt` (and the screen) lists, for every element it ranks, the price and form assumed
  (e.g. carbon as anthracite coal), the import reliance and commodity it refers to, the
  publication each came from, and the resulting weight. `scan.csv` has `O_target`, `P_target`,
  `econ_weight` and `score` columns.
- Enriched isotopes without their own price row are priced as the natural element (the
  enrichment cost is not included); the note says so.

The data are `isotopia_py/data/element_economics.csv` (`isotopia_py/economics.py`), the
"Pysotopia indices" sheet of the team workbook `Element_Prices_per_Gram_USD.xlsx`.

## Matrix solver

`matrix.py` is the general solver for multiple hits. It stacks all nuclides in
a vector and solves dN/dt = M N exactly with a matrix exponential (manual
Eq. 4.1), so the time grid only chooses output points. M holds every decay
branch (isomeric transitions, chains of any length, read by `decaylib.py`)
and, during irradiation, the reactions on the target and, optionally, on its
products inside an A/Z window. The main run uses it by default (double hitting,
below).

Decay only:

```python
from isotopia_py.matrix import decay
inv = decay({(42, 99, 0): 1e15}, times=[0, 3600, 86400])   # Mo-99, times in s
inv[(43, 99, 1)]            # Tc-99m atoms at each time
inv.activity((43, 99, 1))   # Tc-99m activity [Bq]
inv.warnings                # truncated chains, untracked fission, data issues
```

Irradiation, with the beam, target and reaction rates of a port run:

```python
from isotopia_py import run
from isotopia_py.irradiation import Irradiation, irradiate, isotopia_times
st = run(open("isotopia.inp").read().splitlines(), outdir="results")
irr = Irradiation.from_state(st)                 # target, N0, R_T, R_T->i, times
inv = irradiate(irr, isotopia_times(st))         # ISOTOPIA's 101 output times
inv[(43, 99, 1)]                                 # Tc-99m atoms
inv.warnings                                     # also rate inconsistencies
```

Differences from ISOTOPIA in this mode are listed in `irradiation.py`: full
decay feeding (defects 1-4), target decay and refeeding of the target by
decay, and state-resolved isomer rates. A product missing from the decay
library stops the run with the file and nuclide; pass `on_missing="warn"` to
keep it as a chain end with a warning. For a natural target, `run` keeps only
the last isotope, so `from_state` has to be called per isotope.

Multiple hits: every nuclide inside an A/Z window around the target that has
cross sections in the library is hit too. Its rates are ISOTOPIA's own sum
over the energy grid and weights (rebuilt from the port and checked against
every target rate), applied to its library files:

```python
from isotopia_py.daughters import Window, irradiate_with_hits
inv = irradiate_with_hits(st, Window(A_below=8, A_above=2, Z_below=3, Z_above=2))
inv[(43, 98, 0)]               # Tc-98, made only by second hits at 12-16 MeV
inv[(0, 0, 0)]                 # atoms that left the window ("outside_window")
```

Hit nuclides deplete the way ISOTOPIA actually depletes the target: at the
non-elastic rate for charged particles and photons, and at the total cross
section (elastic included) for neutrons with self-shielding. Every nuclide with
cross sections in the library is hit, whatever its half-life. The library has
unstable nuclides as targets only if they live about a day or longer, so a nuclide
without cross sections is assumed not to be hit if it lives less than a day; if it
is stable, lives a day or longer or has no decay data, its cross sections are
missing and it is reported (warnings, and in the main run `isotopia.out` and
`missing_cross_sections.txt`). Assumptions and limits are in the `daughters.py`
docstring.

`isotopia_compat.compat_inventory(st)` reproduces the port's own equations,
defects included, with the same matrix machinery. It exists to check the
solver against the port and is not a physics model.

Tests: `tests/test_matrix.py` (decay), `tests/test_irradiation.py`
(closed-form irradiation cases; compatibility mode against the port on every
sample; full mode against the port for products that neither code feeds by
decay) and `tests/test_daughters.py` (multiple hits: closed forms, the rebuilt
weights against every port rate, perturbation theory on p + Mo-100). The
Mo-100 hit tests need the daughters' library folders (`p/Mo099`, `p/Tc099`,
...). Run them with `python -m pytest`.

## Checking against the reference outputs

ISOTOPIA 2.23's results for each sample are stored in `samples/<case>/org/`, so the port is
checked against them without running ISOTOPIA 2.23 itself.

```bash
python scripts/run_samples.py                    # all samples vs samples/*/org
python scripts/run_samples.py p-Mo100-Tc099m     # one sample
python scripts/run_samples.py --ref runs/earlier # vs another folder of results, one per case
pytest                                           # same, plus unit tests
```

`scripts/run_samples.py` writes the Python results to `runs/python/<case>/` and
reports, per file, whether it is identical to the reference or within tolerance.

The port's defaults differ from ISOTOPIA 2.23's in two places: the density table (item 3
below) and the stopping power (item 9). The sample checks therefore run with ISOTOPIA 2.23's
settings, `run(..., fortran_defaults=True)`. From the command line that is
`python -m isotopia_py isotopia.inp --fortran-defaults`.

## Precision

ISOTOPIA stores nearly everything in single precision (`real(sgl)`) and solves
the production equations in double. The port keeps the same precision in the
same places (`numpy.float32` for `sgl` quantities), which is what makes the
output identical rather than merely close. Three consequences for anyone editing
the code:

* Keep `S(...)` (float32) on quantities that are `sgl` in ISOTOPIA 2.23 if you
  want to stay digit-identical. If you don't care about that, you can drop them.
* NumPy 1.x returns float64 for `float32 ** 2`; write `x * x` instead.
* Two correct builds still differ in the last digit where a result is the small
  difference of large numbers. `Ru099.act` in the Mo-100 sample is such a case:
  a stable nuclide fed only by Tc-99 decay (half-life 2e5 years) — the macOS
  and Linux builds of ISOTOPIA 2.23 disagree there too. `compare.py` allows for this
  kind of noise (see its docstring).

## Differences from ISOTOPIA 2.23

The first commit of the port (`d7794d2`) reproduces ISOTOPIA 2.23 exactly,
including two bugs. Each is fixed in its own later commit so the effect can be
seen in the history:

1. **`xsfile` isomer index** (`inputdeck.read_keywords`): the file name was stored under the
   isomer index read from the *previous* `xsfile` line, because the index is
   read after it is used. No sample uses `xsfile`, so outputs are unchanged.
2. **Stale inventories for natural targets** (`kinetics.py`): the per-nuclide arrays are only zeroed for nuclides the
   current isotope run produces. A nuclide made by one isotope but not the
   next kept its old inventory, which the next run (a) added to the natural
   totals again, weighted by *its* abundance, and (b) used as a decaying parent
   during cooling. For natural Ga, nuclides made only by Ga-69 came out
   1/0.601 = 1.66 times too high, and some cooling-phase inventories were off
   by orders of magnitude (Cu-66). The port clears the inventories at the start
   of every isotope run; `tests/test_samples.py::test_natural_abundance_weighting`
   checks that the merged result is the abundance-weighted sum of the
   per-isotope results. Single-isotope targets are unaffected. The team's copy
   of ISOTOPIA 2.23, `isotopia_midas`, has the same fix (it clears `Niso` and `Nisorel` at
   the start of each run), and the references for the two
   natural-target samples, `p-Ga000-Ge068` and `p-Rb000-Sr082`, were
   regenerated with it, so the port matches them like every other sample.

Later changes that are not in ISOTOPIA 2.23:

3. **Default densities** (`constants.RHOTABLE`): ISOTOPIA 2.23's table
   gives no source or temperature, and mixes conventions (gases at 0 °C;
   graphite at its ideal-crystal density, 2.267 g/cm^3; neon at `9.0e-3`,
   ten times the density of neon gas). `constants.RHOTABLE` now holds the
   group's element data table, for Z = 1–99: values at 25 °C (gases at
   101.325 kPa) from the CRC Handbook (107th ed.) density table or the
   ideal-gas law (Br: from Marcus 2016's density equation at 25 °C, since the
   CRC value has no temperature; Os and Ir: from fits to Arblaster's density
   tables at 25 °C, since the CRC values are at 20 °C; Am: from the 1962
   lattice-parameter equations of McWhan et al. at 25 °C, since the CRC density
   table's 12 is not supported by the lattice; Bk: X-ray densities for Bk-247
   from the lattice parameters at 298.15 K in Morss et al. 2006, Table 15.8,
   because the CRC density table lists only beta-Bk; Es: X-ray density for
   Es-252 from the same table, since the CRC gives none). Not confirmed at 25 °C,
   as listed in `constants.py`: At and Fr (Arblaster 2018, room temperature, both
   estimates). Every sample takes its
   density from this table, so `tests/test_samples.py` runs the samples with
   `fortran_defaults=True`, which uses the original table
   (`constants.RHOTABLE_FORTRAN`), to keep checking the port against the
   ISOTOPIA 2.23 reference outputs.
4. **No unverified densities**: Fm to Og (Z = 100–118) have no measured
   density, so they have no default; the input must give `rho`,
   otherwise the run stops with an error. (ISOTOPIA 2.23 used a placeholder of
   13.5.) No sample target is affected.
5. **Elements up to Z = 118**: ISOTOPIA 2.23's tables run to Z = 124, with the
   labels `B9`, `C0`–`C4` for the unmade elements 119–124. These are removed
   (`NUMZ = 118`), and `element` with Z > 118 is an input error.
6. **Allotrope message**: when the target density is taken from the table
   and the element has more than one solid form in the group's element data
   table (C, P, S, Se, Sn, Bk), the summary output lists the other densities and
   says which default is used, so the user can choose another with `rho`.
   No sample target is one of these elements.
7. **SRIM stopping tables** (new):
   - `isotopia_py/srim_tables/` holds SRIM stopping per atom, in eV/(1E15 atoms/cm2), for
     protons, deuterons, tritons, helium-3 and alphas in the 84 elements with a standard
     atomic weight and the 8 radioactive elements up to U (all 92 elements from H to U),
     from 1 keV to 250 MeV.
   - `isotopia_py.srim` reads them and converts to MeV/cm for a given density and atomic mass:
     `load_table("p", 42).stopping_power(E, rho, mass)`.
   - They are meant to replace the Bethe-Bloch formula (manual Eq. 4.29), which fails at
     low energy. Item 9 says when they are used.
   - The tables are SRIM output, under SRIM's non-commercial terms and not covered by the MIT
     licence; see `isotopia_py/srim_tables/NOTICE`. `isotopia_py/srim_tables/README.md` gives
     how they were made and checked; `scripts/srim/` rebuilds them.
8. **Energy loss through a layer** (new):
   - ISOTOPIA 2.23 takes `Ebeam` and `Eback` and returns the thickness, L = ∫ dE/S (manual
     Eq. 4.23). `isotopia_py.energyloss.RangeTable` solves the same relation both ways:
     `thickness(E_in, E_out)` and `exit_energy(E_in, thickness)`. They are exact inverses.
   - Usage: `RangeTable.from_srim(srim.load_table("p", 42), rho, mass).exit_energy(16.0, 0.02)`.
   - Checks (`tests/test_energyloss.py`): the round trip holds for all 168 SRIM tables; with
     ISOTOPIA's own Bethe-Bloch stopping power it reproduces the thickness in the
     `p-Mo100-Tc099m` reference output (2.097183E-02 cm) and returns `Eback` = 12 MeV from it.
   - Model: mean energy loss only (no straggling), thickness measured along the track, one
     uniform material per layer. A particle that cannot cross the layer gets exit energy 0.
     The module docstring gives the assumptions and their size.
9. **`thickness` as an input and the `stopping` keyword** (charged particles; new):
   - **`thickness`**: a charged-particle target can be given as `Ebeam` and `thickness` [cm]
     in place of `Ebeam` and `Eback`. `Eback` is then calculated (item 8) and the run
     proceeds as before. Giving both `Eback` and `thickness` is an error. For neutrons and
     photons `thickness` means what it always did.
   - **`stopping srim` or `stopping bethe`**: the stopping-power model. The default is the
     SRIM tables where one exists (`p`, `d`, `t`, `h` and `a` in the 92 elements from H to U). Elsewhere the Bethe-Bloch
     formula is used and a warning is written. `fortran_defaults` makes Bethe-Bloch the default.
   - **The two inputs agree**: a run with `Ebeam` and `Eback` prints an effective target
     thickness; a run with `Ebeam` and that thickness returns the same `Eback` and the same
     results (`tests/test_thickness.py`, and `tests/test_samples.py` with the library).
   - **Effect of SRIM**: for `p-Mo100-Tc099m` the target for 16 → 12 MeV is 0.02159 cm
     (Bethe-Bloch with the same density: 0.02101 cm), and the Tc-99m activity is 2.7% higher.
   - **Beam stopping in the target** (thickness beyond the range): with SRIM, `Eback` is set to
     the lowest table energy (1 keV), a warning gives the depth reached, and only that depth
     counts as the effective target. With Bethe-Bloch the run stops with an error, because
     the formula is not valid at low energy.
   - **Atoms per cm3** are N_A ρ / M. M is the mass number of the target isotope, as in
     ISOTOPIA 2.23. For a natural target (`mass 0`) it is the abundance-weighted mass number, so
     all isotopes of the element share one material, one `Eback` and one thickness. ISOTOPIA
     2.23's own configuration keeps each isotope's mass number, to reproduce its outputs.
     For an enriched target, give its real density with `rho`.
   - **Changed modules**: `inputdeck.py` (keywords, checks, input echo), `rates.py`
     (`setup_stopping`, beam spectrum), `run.py`, `state.py`, `kinetics.py` (atoms per cm3),
     `output.py` (two summary lines), `__main__.py`, `constants.py`.
10. **Numbered layers around the target** (`layer`; charged particles; new):
   - **Input**: `layer <n> <element or alloy> <thickness in cm> [density in g/cm^3]` for each capsule
     layer, and `layer <n> target` to say which layer is the target. The beam crosses layer
     1 first, then 2, 3, ...; the numbers must run 1, 2, 3, ... with each used once, and the
     lines can be in any order. The target's material still comes from `element`, `mass` and
     `rho`, and its thickness from `thickness` (or `Eback`). Example, an aluminium capsule:
     ```text
     projectile p
     element Mo
     mass 100
     Ebeam 18.
     thickness 0.02
     layer 1 Al 0.0254
     layer 2 target
     layer 3 Al 0.0254
     ```
   - **`Ebeam`** is the beam energy before layer 1. The energy entering the target is
     calculated and used for the run; the summary prints both, and a table of the stack
     with the energy entering and leaving each layer and the heat left in it.
   - **Heat** in a layer is the beam power it absorbs, as for the target
     (`Produced heat in target`, manual Sec. 7.1): heat [kW] = 1000 × Ibeam [A] × (E-in − E-out) [MeV] /
     projectile charge number. Ibeam / (z e) is the number of particles per second and each
     leaves E-in − E-out in the layer. Energy carried away by reaction products is neglected.
   - **Check**: a target behind a layer gives the same results as the bare target hit at the
     degraded energy, and layers behind the target leave its results unchanged
     (`tests/test_layers.py`, and `tests/test_samples.py` with the library).
   - **Layers are pure elements at the density of `constants.RHOTABLE`** (25 °C) unless a
     density is given, and always use the SRIM tables (`p`, `d`, `t`, `h` and `a` in the 92 elements from H to U).
     The PNNL alloys of item 13 can be layers too (item 15); other compounds are not
     available yet.
   - **A beam that stops**: before the target it is an error, because nothing reaches the
     target. In the target or in a later layer it is a warning, and the layers behind are
     marked "not reached by the beam".
   - **Limits**: mean energies only (no straggling, no beam spread from scattering); every
     layer is uniform and crossed along its thickness.
   - **Changed modules**: `inputdeck.py` (keyword, checks, input echo), `rates.py`
     (`setup_stopping`), `state.py` (`Layer`, `target_layer`), `output.py` (layer table).
11. **Isotope production in the layers** (new; for choosing capsule materials):
   - Every layer the beam reaches is also run as a target of its own: the natural element
     at the layer's density, the same beam, current, area and times, between the E-in and
     E-out of the layer table (or, if the beam stops in the layer, from E-in down to the
     1 keV floor of the SRIM table). The equations are those of the target run (manual
     Eq. 4.20-4.28).
   - **Output**: the complete ISOTOPIA output of each layer in the folder
     `layer<n>_<element>` of the output directory, and at the end of the main output a list
     per layer of the radioactive products with their activity at the end of irradiation
     and half-life.
   - **Missing data**: a layer whose element has no abundance file or no cross-section
     library gets a warning in the main output in place of results; the run continues.
   - **Limits**: only the primary beam is followed, at its mean energy. Activation by
     secondary neutrons or other particles from the target or a neighbouring layer is not
     included, and it can matter for capsule choice. Layers are natural elements (or alloys
     of natural elements, item 15), from `files/abundance`: an `abundance` file given for the
     target applies to the target alone.
   - **Check**: the folder of a layer holds the same results as running that layer alone
     (`tests/test_samples.py`).
   - **Changed modules**: `run.py` (`layer_production`), `output.py`
     (`layer_production_out`).
12. **Thin targets keep their products** (changed rule; `fortran_defaults` keeps the old one):
   - ISOTOPIA 2.23 keeps a product only if a *tabulated* energy with a positive cross section
     lies between Eback and Ebeam. A thin target can lose
     less energy than the spacing of the table, and then every product was dropped: a
     0.004 cm Mo-100 foil at 15.9 MeV gave 2 products, at 16.2 MeV 30.
   - Now a product is kept if the linearly interpolated cross section is positive somewhere
     in the window, the same interpolation the reaction-rate integral uses
     (manual Eq. 4.20). Rates of products that were already kept do not
     change.
   - **Check**: the production of the windows 16.2 → 15.9 and 15.9 → 15.2 MeV adds up to
     that of 16.2 → 15.2 MeV for every product, to 2 × 10⁻⁵ (`tests/test_samples.py`).
   - **Effect on the samples**: none under `fortran_defaults`. Without it, a product whose
     threshold lies between the last table energy inside the window and the next one
     outside it can now appear with a small rate.
   - **Changed module**: `data.py` (`crosssections`, `_positive_in_window`).
13. **Alloys from PNNL-15870 Rev. 2: definitions and SRIM tables** (new):
   - 29 alloys, `p`, `d`, `t`, `h` and `a` in each, 1 keV to 250 MeV, with the same SRIM
     settings as the element tables: `srim.load_alloy_table("p", "SS316")`.

     | Name | PNNL material | Name | PNNL material |
     |---|---|---|---|
     | `Al2024` `Al2090` `Al3003` `Al4043` `Al5086` `Al6061` `Al7075` | 8–14 (aluminum alloys) | `SS202` `SS302` `SS304` `SS304L` `SS316` `SS316L` | 329–334 |
     | `Brass`, `Bronze` | 47, 51 (typical compositions) | `SS321` `SS347` `SS409` `SS440A` `SS440B` `SS440C` | 335–340 |
     | `IN600` `IN625` `IN718` | 168–170 (Inconel) | `SS304B4` (boron stainless), `HT9` | 324, 325 |
     | `TiGr5` (Ti-6Al-4V) | 365 | `Zry2`, `Zry4` (Zircaloy) | 405, 406 |

   - **Tables**: all 29 alloys, for p, d, t, h and a (made with
     `scripts/srim/make_alloy_tables.py`). SR Module accepted Inconel 625 (13 elements), HT9
     (14) and Inconel 718 (15), though TRIM allows 12 per layer. `tests/test_srim.py` checks
     each table's header against its composition and density, and its stopping against
     Bragg's rule from the element tables: the largest difference is 0.11% (SS202), at the
     level of SRIM's 4 printed digits.
   - **Compositions** (`isotopia_py/srim_tables/alloy_composition.csv`): the weight fractions
     of [PNNL-15870 Rev. 2](https://www.pnnl.gov/main/publications/external/technical_reports/PNNL-15870Rev2.pdf),
     each alloy's material number and PNNL's basis (standard or data sheet, which elements at
     the middle of their ranges) in the `composition_source` column of `alloys.csv`. Only
     alloys in PNNL's compendium are included (316H, which PNNL does not list, was removed).
     Brass and Bronze are PNNL's "typical compositions" (averages, trace elements left out),
     flagged in the output when used.
   - Weight fractions are converted to the atom fractions SRIM needs with the CIAAW atomic
     weights of the data sheet; PNNL's printed atom fractions are kept beside them
     (`pnnl_atom_fraction`) and agree to their 6 decimals. The exceptions are Li (Al2090)
     and B (SS304B4): PNNL uses the midpoints of their CIAAW intervals (6.9675, 10.8135), the
     data sheet the abridged values (6.94, 10.81), which moves the Li fraction by 0.4% and the
     B fraction by 0.03%.
   - **Density**: PNNL's value, as printed (`alloys.csv`; 8.00 g/cm³ for 316 and 316L).
   - **Check**: each alloy table equals the atom-weighted sum of its element tables (Bragg's
     rule, which SRIM applies to alloys) to 0.07% (`tests/test_srim.py`). Within the ASTM
     ranges, the composition changes the stopping per gram by under 0.4% for protons and
     0.9% for alphas above 0.1 MeV.
   - **Usable as layers**: `layer <n> Al6061 <thickness>` (item 15), once the alloy's tables exist.
   - **Changed module**: `srim.py` (alloy tables: `alloy_inputs`, `load_alloy_table`;
     `read_table` accepts several target elements). New: `scripts/srim/make_alloy_tables.py`.
14. **User cross sections with `crosspath y`** (changed keyword; `xslibrary.py`):
   - In ISOTOPIA 2.23, `crosspath <folder>` names the whole library folder (manual p. 35),
     and a path shorter than the default is typed over the start of it. Here `crosspath`
     is a switch (`y`/`n`, default `n`): with `y`, each table is read from `user.libs/` in
     this repository when it is there and from `isotopia.libs/` otherwise, file by file,
     and a target's products are those in either folder. Any other value is an input error,
     so no folder outside the repository can be named.
   - `user.libs/` holds any subset of tables, with the same folders and file names as
     `isotopia.libs/` (see `user.libs/README.md`). Only that README is committed; the tables
     stay local, like the library.
   - This covers the port's reads (`data.py`, `checkfiles`) and double hitting
     (`daughters.py`). Neither folder is ever written to. The layers of a stack follow the
     same switch. The optimal-route script takes `--crosspath`: targets of both folders are
     candidates and every run has `crosspath y`.
   - **Reported**: the main output warns with the number of tables taken from `user.libs/`,
     listed in `user_cross_sections.txt`, and flags a run that used none (usually a wrong
     layout or file name); the optimal-route summaries state the data source and list the
     tables under Warnings.
   - **Caution**: tables from two sources need not agree, e.g. user residual-production
     cross sections against the default non-elastic cross section that sets the target
     burnup. Single products can also be replaced with `xsfile` (manual p. 59), which
     takes precedence over both folders.
   - **Changed modules**: `inputdeck.py` (keyword, `user_directory`, folder check, input
     echo), `data.py`, `daughters.py`, `output.py` (`user_library_out`), `run.py`,
     `state.py` (`userpath`, `user_tables`), `scripts/optimal_route_v4_step_beam.py`
     (`--crosspath`). New: `xslibrary.py`, `user.libs/README.md`, `tests/test_xslibrary.py`.
15. **Alloy layers** (new): `layer <n> SS316 <thickness in cm> [density]`, likewise any alloy
    of `srim_tables/alloys.csv` that has its tables (any case; item 13).
   - **Energy loss**: the alloy's own SRIM table (stopping per average atom), at its density
     (PNNL's, from `alloys.csv`, unless one is given) and its mean mass per atom, so
     S [MeV/cm] = stopping per atom × N_A ρ / M_mean. The stack table lists the alloy by name.
   - **Production**: the layer is run once per element of the alloy, in the same energy window
     as the layer, each at its weight fraction of the density (atoms of element i per cm³ =
     N_A w_i ρ / M_i) and slowed down by the alloy's stopping power, not its own. The
     production rate of each product is then N_A w_i ρ / M_i × (I / z e) × ∫ σ_i(E) / S_alloy(E) dE
     (manual Eqs. 4.23-4.28 with the stopping power of the alloy). The production and decay
     equations are linear in the target atoms, so the alloy's products are the sums over its
     elements; a nuclide made from two elements adds up exactly.
   - **Output**: each element's full output in `layer<n>_SS316/<element>/` (its input echo
     notes the alloy: `medium SS316`; its `rho` is the element's share of the density, and
     its heat is that of the whole layer), and in the main output the elements with their
     weight fractions and one summed list of radioactive products. An element without data
     is warned about and named as left out of the sum.
   - **Assumptions**: compositions are PNNL's nominal ones (an assumption noted in the
     `flag` column of `alloys.csv` is repeated in the output); each element's natural isotopic abundances (`files/abundance`); the alloy is
     uniform. The element runs use the abundance-weighted mass number for atoms per cm³, as
     natural targets do, against the CIAAW mean mass of the stack (a 0.1% difference).
   - **Check** (`tests/test_alloy_layers.py`): energy loss against an independent table of
     the alloy; each element run's path length equals the layer thickness; with a flat cross
     section an element in the alloy and the same element alone (same atoms per cm³, same
     energies) differ exactly by the ratio of their path lengths, as Eq. 4.25 requires; the
     summed list equals the sum of the element runs.
   - **Not yet**: an alloy as the target itself.
   - **Changed modules**: `state.py` (`Layer.alloy`, `Layer.material`, `State.medium`),
     `inputdeck.py` (keyword, density, check, echo), `rates.py` (`_layer_range_table`,
     `_setup_in_alloy`), `run.py` (`layer_production`, `_layer_run`, `run(medium=...)`),
     `output.py` (`layer_production_out`, `_summed_products`, stack table). New:
     `tests/test_alloy_layers.py`.
16. **Automatic figures, for the daughter and all products** (new):
   - **Always**: `python -m isotopia_py` writes the figures of *Figures* above, and
     `figures_summary.txt`, into the output directory (`-o`) after every run, without any
     input line. `isotopia_py.run` itself draws nothing, so the library and the tests are
     unchanged; a run with `-o` that prints only to the terminal still gets its figures.
   - **No figures**: the input line `plot none` (also `plot no`, `plot n`, `plot off`), or
     `--no-plot` on the command line, makes the run write no figures. `--no-plot` overrides
     the input's `plot` line. `scripts/optimal_route_v4_step_beam.py --no-plot` skips the
     figures of its ranked routes. With `plot none`, matplotlib is not loaded at all.
   - **Memoized runs**: the caches of the cross-section tables (`daughters._xs_table`) and of
     the decay library (`kinetics._decay_library`) are shared by repeated runs in one process,
     and they never plot. `isotopia_py.run` never loads `isotopia_py.plots`, and a second run in
     the same process writes no figure (`tests/test_plot_keyword.py`).
   - **Daughter**: `plots.default_daughter`, the product (not the target) with the largest
     activity at the end of irradiation. `figures_summary.txt` says which nuclide was plotted.
     With a `plot <nuclide>` line (any case: `Cu64`, `Tc99m`, `Tc99_m1`, `Sb120m2`, `Sb120n`)
     or `--plot`, that nuclide is plotted instead.
   - **All products**: `activities_all.png` shows the activity over irradiation and cooling of
     every radionuclide the run produces (the 40 largest by peak activity, with the total), and
     `figures_summary.txt` lists the largest activities at the end of irradiation.
   - **Ranked pathways** (`scripts/optimal_route_v4_step_beam.py`): after the ranking is written,
     every ranked route gets its figures in `plots/<rank>_<projectile>-<target>_<energy>/` of the
     search's output folder, at its best energy, for the search's desired isotope. Each folder has
     the route's full isotopia_py output; `plots/index.txt` lists the routes in rank order. A
     search with many routes takes time (about 1 min per route with its figures). The step-beam
     search (`--steps`) gets no route figures.
   - **Terminal**: the summary still goes to standard output; progress and where the figures
     are go to standard error, so they show in the terminal when the summary is redirected.
   - **Checks before the run**: a name that cannot be read and a natural target (`mass 0`;
     the figures need one isotope) stop it with an `ISOTOPIA-error`. After the run, a nuclide
     the run does not make gives an error (exit status 1) and no figures; the run's own output
     is complete.
   - **Layers**: the figures are of the target; layer runs do not get the keyword.
   - **Changed modules**: `inputdeck.py` (keyword, `parse_nuclide`, checks, echo), `state.py`
     (`State.plot`), `run.py` (`_TARGET_KEYWORDS`), `plots.py` (`make_figures`, `FIGURES`,
     moved from `scripts/plot_route.py`, which now calls it), `__main__.py` (`--plot`). New:
     `tests/test_plot_keyword.py`.
17. **One input file for a run and a search** (new):
   - `python -m isotopia_py` takes both kinds of file. With `element` and `mass` it runs the
     target, as before. With `want <isotope>` and no target it runs the optimal-route search
     (`scripts/optimal_route_v4_step_beam.py`), whose settings are now input keywords with
     the same names as in a run (`projectile`, `Ebeam`, `thickness`, `Ibeam`, `Tirrad`,
     `Tcool`, `fluxtotal`, `crosspath`, `region`, `wobtain`, `wprice`) plus `rank`, `exclude`, `radioactive`,
     `steps`, `seed` and `jobs`. See *Running*.
   - `want` is the new name of `plot` (both are read); `--want` of `--plot`. `want none` (as
     `plot none`) turns the figures off, in a search those of its ranked routes (`--no-plot`).
   - A run refuses an energy range (`Ebeam 5 30`, which ISOTOPIA 2.23 read as `Ebeam 5`) and
     the search keywords, and a run with neither a target nor `want` says how to give either.
   - **Changed modules**: `inputdeck.py` (`want`, the checks), `run.py` (`_TARGET_KEYWORDS`),
     `__main__.py` (choosing run or search, `--want`, `-o` default), `__init__.py`. New:
     `searchinput.py`, `inputs/run_tc99m.inp`, `inputs/search_tc99m.inp`,
     `tests/test_input_modes.py`.
