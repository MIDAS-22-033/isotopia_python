"""Tests for scripts/optimal_route_v4_step_beam.py.

The first group needs no data. The last group needs files/ and the proton library for
Mo-100 and Ru-101 in isotopia.libs/, both inside this repository (skipped otherwise).
"""
from __future__ import annotations

import importlib.util
import io
import sys
from pathlib import Path

import numpy as np
import pytest

from isotopia_py.inputdeck import data_directories

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "optimal_route", ROOT / "scripts" / "optimal_route_v4_step_beam.py")
opt = importlib.util.module_from_spec(_spec)
sys.modules["optimal_route"] = opt          # dataclasses need the module registered
_spec.loader.exec_module(opt)

from isotopia_py import (
    run_cache,
)
from isotopia_py.run import run

# ---------------------------------------------------------------- names and lists

def test_parse_and_display_names():
    assert opt.parse_nuclide("Tc99_m1") == (43, 99, 1)
    assert opt.parse_nuclide("Tc99_g") == (43, 99, 0)
    assert opt.parse_nuclide("Tc99") == (43, 99, None)
    assert opt.nuclide_name(43, 99, 1) == "Tc99_m1"
    assert opt.nuclide_name(43, 99, None) == "Tc99"
    for bad in ("tc99", "Tc099m", "Xx99", "Tc99_m3"):
        with pytest.raises(ValueError):
            opt.parse_nuclide(bad)


def test_read_nuclide_list(tmp_path):
    f = tmp_path / "exclude.txt"
    f.write_text("# blacklist\nMo99   # comment\nTc99_m1, Ru99_g\n\n")
    assert opt.read_nuclide_list(f) == {(42, 99, None), (43, 99, 1), (44, 99, 0)}
    f.write_text("Mo99\nnot_a_nuclide\n")
    with pytest.raises(ValueError, match="line 2"):
        opt.read_nuclide_list(f)


def test_listed_matching_rules():
    entries = {(42, 99, None), (43, 99, 1)}
    assert opt.listed(42, 99, 0, entries)            # bare entry matches every state
    assert opt.listed(42, 99, 1, entries)
    assert opt.listed(43, 99, 1, entries)
    assert not opt.listed(43, 99, 0, entries)        # Tc99_m1 does not match the ground state
    assert opt.listed(43, 99, -1, entries)           # ISOTOPIA 'total' matches any listed state
    assert not opt.listed(44, 99, -1, entries)


def test_energy_grid():
    g = opt.energy_grid(0.001, 200.0, 1.0)
    assert g[0] == pytest.approx(0.001) and g[-1] == pytest.approx(199.001) and len(g) == 200
    assert opt.energy_grid(1.0, 3.0, 0.5).tolist() == [1.0, 1.5, 2.0, 2.5, 3.0]


def test_candidate_targets_whole_library(tmp_path):
    """Every ground-state library target is returned; in_window marks whether the DI is
    in ISOTOPIA's residual window. Isomeric targets and the DI itself are skipped."""
    lib = tmp_path / "libs"
    for name in ("Mo094", "Mo098", "Mo100", "Ru104", "Ru105", "Tc099m", "Au197", "C012"):
        (lib / "p" / name).mkdir(parents=True)
    ab = tmp_path / "code" / "files" / "abundance"
    ab.mkdir(parents=True)
    (ab / "z042").write_text("".join(f"{42:4d}{a:4d}{10.0:11.6f}\n" for a in (94, 98, 100)))
    (ab / "z044").write_text(f"{44:4d}{104:4d}{10.0:11.6f}\n")
    (ab / "z079").write_text(f"{79:4d}{197:4d}{100.0:11.6f}\n")
    (ab / "z006").write_text(f"{6:4d}{12:4d}{98.9:11.6f}\n")
    warnings: list[str] = []
    targets = opt.candidate_targets((43, 99, 1), 2, str(tmp_path / "code"), str(lib), False, warnings)
    window = {t.name: t.in_window for t in targets}
    # Ru105 is radioactive (not in the abundance file), so it needs --include-radioactive
    assert window == {"Au197": False, "C12": False, "Mo94": False, "Mo98": True, "Mo100": True,
                      "Ru104": True}
    assert any("Tc099m" in w and "isomeric" in w for w in warnings)
    # The DI's own ground state is not a production route; its isomer from it is
    warnings.clear()
    (lib / "p" / "Tc099").mkdir()
    (ab / "z043").write_text(f"{43:4d}{99:4d}{10.0:11.6f}\n")
    names = [t.name for t in opt.candidate_targets((43, 99, 0), 2, str(tmp_path / "code"), str(lib),
                                                   False, warnings)]
    assert "Tc99" not in names and any("is the DI itself" in w for w in warnings)
    names = [t.name for t in opt.candidate_targets((43, 99, 1), 2, str(tmp_path / "code"), str(lib),
                                                   False, [])]
    assert "Tc99" in names


def test_residual_window_edges():
    """ISOTOPIA window for p + target: Z = Zt+2 .. Zt+1-10, A = At+1 .. At+1-20."""
    w = opt.in_residual_window
    assert w(42, 100, 2, (43, 101, 0)) and w(42, 100, 2, (43, 81, 0))       # A edges
    assert not w(42, 100, 2, (43, 102, 0)) and not w(42, 100, 2, (43, 80, 0))
    assert w(42, 100, 2, (44, 90, 0)) and w(42, 100, 2, (33, 90, 0))        # Z edges
    assert not w(42, 100, 2, (45, 90, 0)) and not w(42, 100, 2, (32, 90, 0))


# ---------------------------------------------------------------- ranking metrics

def _row(target, ebeam, rate, eoi, eoc):
    return {"projectile": "p", "target": target, "stable": True, "Ebeam_MeV": ebeam,
            "Eback_MeV": ebeam - 5, "Leff_cm": 0.05, "m_rate": rate, "m_rate_unit": "g/(mA h)",
            "m_EOI_g": eoi, "m_EOC_g": eoc, "status": "ok", "note": ""}


def test_metric_choice_changes_ranking(tmp_path):
    """Route A wins on initial rate and EOI mass, route B on end-of-cooling mass;
    the summary names the winner of the chosen metric and lists all three."""
    rows = [_row("Aa10", 20.0, 9e-6, 1e-4, 1e-6), _row("Aa10", 30.0, 1e-6, 1e-5, 1e-7),
            _row("Bb10", 25.0, 1e-6, 5e-5, 3e-5)]
    for metric, winner in (("rate", "Aa10"), ("eoi", "Aa10"), ("eoc", "Bb10")):
        args = opt.parse_args(["Tc99_m1", "-p", "p", "--de", "1", "--metric", metric])
        text = opt.write_outputs(tmp_path / metric, "Tc99_m1", rows, [], args)
        optimal = next(ln for ln in text.splitlines() if ln.startswith("OPTIMAL"))
        assert f"OPTIMAL ({metric}): {winner}" in optimal
        assert "rate: Aa10(p,x)Tc99_m1 at Ebeam = 20 MeV" in text
        assert "eoc: Bb10(p,x)Tc99_m1 at Ebeam = 25 MeV" in text
    header = (tmp_path / "eoc" / "scan.csv").read_text().splitlines()[0]
    assert "m_EOC_g" in header and "m_rate" in header and "Bq" not in header


def test_molar_mass_from_endf_record(tmp_path):
    """AWR is read from the MF1/MT451 first line of the decay file; a nuclide
    without a record stops with LookupError instead of a guessed mass."""
    d = tmp_path / "files" / "decay"
    d.mkdir(parents=True)
    head = " 4.210000+4 9.900000+1         -1          0          2          11000 1451    1\n"
    (d / "z042").write_text(head)
    assert opt.molar_mass(str(tmp_path), 42, 100) == pytest.approx(99.0 * opt.NEUTRON_MASS_U)
    with pytest.raises(LookupError, match="Mo101"):
        opt.molar_mass(str(tmp_path), 42, 101)


# ---------------------------------------------------------------- economic weighting

def test_route_figures_follow_the_economic_ranking(tmp_path, monkeypatch):
    """The figures of the ranked routes are drawn in the order of summary.txt: mass x economic
    weight. (Before the economic weights, this read a --rarity option that no longer exists.)"""
    from types import SimpleNamespace
    rows = [_row("Ga71", 20.0, 1e-6, 1.2e-5, 1.2e-5), _row("Zn68", 20.0, 1e-6, 1e-5, 1e-5)]
    rows[0]["econ_weight"], rows[1]["econ_weight"] = 0.5, 1.0     # Zn68 wins on score
    k0 = opt.PARSYM.index("p")
    specs = [SimpleNamespace(k0=k0, target=SimpleNamespace(name=t), ebeam=20.0)
             for t in ("Ga71", "Zn68")]
    drawn: list[str] = []
    monkeypatch.setattr(opt, "_route_figures", lambda job: drawn.append(job[1].name))
    args = opt.parse_args(["Ge70", "-p", "p", "--de", "1"])
    text = opt.write_route_figures(tmp_path, "Ge70_g", rows, specs, args)
    assert drawn == ["01_p-Zn68_20MeV", "02_p-Ga71_20MeV"]
    assert text.index("Zn68") < text.index("Ga71")


def test_route_figures_runs_the_route_and_draws_it(tmp_path, monkeypatch):
    """_route_figures itself runs the route and plots it. The test above replaces it, so
    this one calls it with the run and the plotting stubbed. (It once called a `run` the
    script no longer imported, and every search with route figures stopped with a NameError.)"""
    from types import SimpleNamespace

    from isotopia_py import plots
    run_module = sys.modules["isotopia_py.run"]   # isotopia_py.run is also the function's name
    calls = {}

    def fake_run(lines, out=None, outdir=None):
        calls["run"] = (list(lines), outdir)
        out.write("summary\n")
        return "state"

    monkeypatch.setattr(run_module, "run", fake_run)
    monkeypatch.setattr(plots, "make_figures",
                        lambda st, di, folder: calls.setdefault("plot", (st, di, folder)))
    folder = tmp_path / "01_p-Mo100_16MeV"
    spec = SimpleNamespace(lines=["projectile p", "element Mo", "mass 100", "Ebeam 16"])
    assert opt._route_figures((spec, folder, (43, 99, 1))) == str(folder)
    assert calls["run"] == (spec.lines, str(folder))
    assert calls["plot"] == ("state", (43, 99, 1), str(folder))
    assert (folder / "isotopia.out").read_text(encoding="utf-8") == "summary\n"


def test_region_and_weight_arguments():
    args = opt.parse_args(["Cu64", "-p", "p", "--de", "1"])
    assert args.region == "us" and args.w_obtain == 0.0 and args.w_price == 0.0
    args = opt.parse_args(["Cu64", "-p", "p", "--de", "1", "--region", "cn",
                           "--w-obtain", "0.7", "--w-price", "0.3"])
    assert (args.region, args.w_obtain, args.w_price) == ("cn", 0.7, 0.3)
    for bad in (["--w-price", "1.5"], ["--w-obtain", "-0.1"], ["--region", "ru"]):
        with pytest.raises(SystemExit):
            opt.parse_args(["Cu64", "-p", "p", "--de", "1", *bad])


def test_economic_weight_reorders_routes(tmp_path):
    """score = mass x (1 - w_O O)(1 - w_P P) from the region's data; zero weights keep the mass
    ranking; every ranked target gets a data note with its form and sources."""
    from isotopia_py import economics as E
    rows = [_row("Ga71", 20.0, 1e-6, 1.2e-5, 1.2e-5), _row("Zn68", 20.0, 1e-6, 1e-5, 1e-5)]
    args = opt.parse_args(["Ge70", "-p", "p", "--de", "1"])
    warnings: list[str] = []
    opt.apply_economics(rows, "m_EOC_g", args, warnings)
    assert all(r["econ_weight"] == 1.0 for r in rows)
    text = opt.write_outputs(tmp_path / "zero", "Ge70_g", rows, warnings, args)
    assert "Ga71(p,x)" in next(ln for ln in text.splitlines() if ln.startswith("OPTIMAL"))
    assert "Target material data (region: United States" in text and "source:" in text
    # U.S.: gallium is 100% imported, zinc much less -> full obtainability weight flips the order
    args = opt.parse_args(["Ge70", "-p", "p", "--de", "1", "--w-obtain", "1"])
    opt.apply_economics(rows, "m_EOC_g", args, warnings)
    ga, zn = rows
    ga_e, zn_e = E.lookup(31, 71, 0, "us"), E.lookup(30, 68, 0, "us")
    assert ga["O_target"] == pytest.approx(ga_e.obtainability) == pytest.approx(1.0)
    assert ga["score"] == pytest.approx(1.2e-5 * (1 - ga_e.obtainability))
    assert zn["score"] == pytest.approx(1e-5 * (1 - zn_e.obtainability))
    text = opt.write_outputs(tmp_path / "us", "Ge70_g", rows, warnings, args)
    assert "Zn68(p,x)" in next(ln for ln in text.splitlines() if ln.startswith("OPTIMAL"))
    # China: gallium is domestic (obtainability 0), so Ga71 is back on top
    args = opt.parse_args(["Ge70", "-p", "p", "--de", "1", "--w-obtain", "1", "--region", "cn"])
    opt.apply_economics(rows, "m_EOC_g", args, warnings)
    text = opt.write_outputs(tmp_path / "cn", "Ge70_g", rows, warnings, args)
    assert "Ga71(p,x)" in next(ln for ln in text.splitlines() if ln.startswith("OPTIMAL"))
    assert "region: China" in text


# ---------------------------------------------------------------- step beam: solver checks

def _problem(P, D, energies=(10.0, 20.0), P_T=None, N_T0=1e20, t_irr=1e5, t_cool=0.0, di=1):
    P = np.asarray(P, dtype=float)
    return opt.StepProblem(np.asarray(energies, float), P,
                           np.zeros(len(P)) if P_T is None else np.asarray(P_T, float),
                           np.asarray(D, dtype=float), N_T0, t_irr, t_cool, di)


def test_step_solver_matches_bateman_single_product():
    """One product, constant source P, decay lambda: N(T) = P/lambda (1 - e^-lambda T),
    then e^-lambda tc in cooling. With two steps (P1 until t1, then P2):
    N(T) = P1/lambda (e^-lambda (T-t1) - e^-lambda T) + P2/lambda (1 - e^-lambda (T-t1))."""
    lam, T, tc = 2e-5, 1e5, 3e4
    P1, P2 = 1e10, 4e10
    prob = _problem([[0, P1], [0, P2]], [[0, 0], [0, -lam]], t_irr=T, t_cool=tc)
    eoi, eoc = prob.evolve([10.0], [T])
    assert eoi[1] == pytest.approx(P1 / lam * (1 - np.exp(-lam * T)), rel=1e-10)
    assert eoc[1] == pytest.approx(eoi[1] * np.exp(-lam * tc), rel=1e-10)
    t1 = 0.3 * T
    eoi, _ = prob.evolve([10.0, 20.0], [t1, T - t1])
    exact = (P1 / lam * (np.exp(-lam * (T - t1)) - np.exp(-lam * T))
             + P2 / lam * (1 - np.exp(-lam * (T - t1))))
    assert eoi[1] == pytest.approx(exact, rel=1e-10)


def test_step_solver_stiff_chain_and_burnup():
    """Source into B (lambda_B = 1e3 /s, very short) -> C (lambda_C = 1e-5 /s): exact
    N_C = P/l_C (1 - e^-l_C t) - P (e^-l_B t - e^-l_C t)/(l_C - l_B); lambdas 8 decades
    apart test the matrix exponential on a stiff system. Target burnup: N_T = N_0 e^-R t."""
    lB, lC, T, P = 1e3, 1e-5, 1e5, 1e9
    D = [[0, 0, 0], [0, -lB, 0], [0, lB, -lC]]
    prob = _problem([[0, P, 0], [0, P, 0]], D, t_irr=T, di=2)
    N = prob.evolve([10.0], [T])[0]
    exact = P / lC * (1 - np.exp(-lC * T)) - P * (np.exp(-lB * T) - np.exp(-lC * T)) / (lC - lB)
    assert N[2] == pytest.approx(exact, rel=1e-9)
    N_T0, P_T = 1e20, 1e15
    prob = _problem([[0, 0], [0, 0]], [[0, 0], [0, 0]], P_T=[P_T, P_T], N_T0=N_T0, t_irr=T)
    assert prob.evolve([10.0], [T])[0][0] == pytest.approx(N_T0 * np.exp(-P_T / N_T0 * T), rel=1e-10)


def test_step_optimiser_finds_parent_then_direct_schedule():
    """The case steps exist for: at 10 MeV the beam makes a long-lived parent B that
    decays into a short-lived DI C; at 20 MeV it makes C directly. For C at EOI the best
    schedule is 10 MeV first (build up B), then 20 MeV, and it beats any constant beam.
    For a DI made only directly, the optimum stays the constant beam."""
    lB, lC, T = 1e-4, 1e-3, 1e5
    D = [[0, 0, 0], [0, -lB, 0], [0, lB, -lC]]
    P = [[0, 1e10, 0], [0, 0, 1e10]]                  # rows: 10 MeV, 20 MeV
    prob = _problem(P, D, t_irr=T, di=2)
    best = opt.optimise_steps(prob, 2, "eoi")
    assert best["atoms"] > best["constant"]["atoms"] * 1.05
    assert best["energies"][0] < best["energies"][1]
    direct = _problem([[0, 0, 1e10], [0, 0, 2e10]], D, t_irr=T, di=2)
    best = opt.optimise_steps(direct, 3, "eoi")
    assert best["atoms"] == pytest.approx(best["constant"]["atoms"], rel=1e-6)
    assert best["constant"]["E"] == 20.0


def test_decay_library_parses_modes(tmp_path):
    """MF8/MT457 sections: half-life, NC energies skipped, NDK modes with daughter state
    (RFS) and branching ratio; multi-particle RTYP 1.5 = beta- then n; fission = loss;
    T1/2 = 0 means stable."""
    def line(vals, ns):
        cells = "".join(f"{f'{v:.5E}'.replace('E', ''):>11}" if isinstance(v, float) else f"{v:11d}"
                        for v in vals)
        return f"{cells}1139 8457{ns:5d}"
    sec_a = [line([42099.0, 98.0, 0, 0, 0, 4], 1), line([1000.0, 1.0, 0, 0, 6, 0], 2),
             line([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 3), line([0.5, 1.0, 0, 0, 18, 3], 4),
             line([1.0, 1.0, 1.0, 0.0, 0.7, 0.0], 5), line([1.5, 0.0, 1.0, 0.0, 0.2, 0.0], 6),
             line([6.0, 0.0, 1.0, 0.0, 0.1, 0.0], 7)]
    sec_b = [line([42100.0, 99.0, 0, 0, 1, 0], 1), line([0.0, 0.0, 0, 0, 6, 0], 2),
             line([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 3), line([0.0, 1.0, 0, 0, 6, 0], 4),
             line([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 5)]
    d = tmp_path / "files" / "decay"
    d.mkdir(parents=True)
    (d / "z042").write_text("\n".join(sec_a + sec_b) + "\n")
    lib = opt.DecayLibrary(str(tmp_path))
    lam, br = lib.get((42, 99, 0))
    assert lam == pytest.approx(np.log(2) / 1000.0)
    assert br == [((43, 99, 1), 0.7), ((43, 98, 0), 0.2), (None, 0.1)]
    assert lib.get((42, 100, 0)) == (0.0, [])
    assert lib.get((42, 101, 0)) is None


# ---------------------------------------------------------------- with the library

ISOTOPIA, LIBS = (Path(d) for d in data_directories())   # this repository
needs_lib = pytest.mark.skipif(not ((ISOTOPIA / "files").is_dir() and (LIBS / "p").is_dir()),
                               reason="needs files/ and isotopia.libs/p in this repository")


def _paths():
    st = opt.State()
    opt.machine(st)
    return st


def _proton_lines(sym, A, ebeam, thickness=0.05):
    """Optimizer-style input: ISOTOPIA solves Eback from the thickness [cm]."""
    return ["projectile p", f"element {sym}", f"mass {A}", "Ibeam 1", "Tirrad 1 d", "Tcool 1 d",
            f"Ebeam {ebeam}", f"thickness {thickness}"]


@needs_lib
def test_mo100_route_mass_and_precursor_exclusion(tmp_path):
    """p + Mo-100 at 20 MeV makes Tc-99m. Its mass must equal (activity / lambda)
    * M / N_A from the same run; listing Mo99 (a beta- precursor) must exclude the
    route; ISOTOPIA's own Leff must match the requested thickness."""
    paths = _paths()
    t = opt.Target(42, 100, True)
    lines = _proton_lines("Mo", 100, 20.0)
    di = (43, 99, 1)
    M = opt.molar_mass(paths.path, 43, 99)
    assert abs(M - 99) / 99 < 0.01                    # sanity: close to the mass number
    row = opt.run_one(opt.RunSpec(di, 2, t, 20.0, None, lines, molar_mass=M))
    assert row["status"] == "ok" and row["m_EOC_g"] > 0
    assert row["Leff_cm"] == pytest.approx(0.05, rel=1e-3)
    assert row["stopping"] == "srim"                  # Mo (Z = 42) has a SRIM table
    st = run(lines, out=io.StringIO(), outdir=str(tmp_path))
    key = (43, 99, 1)
    N_eoc = float(st.activity[key][opt.NUMTIME]) / float(st.lam[key])
    assert row["m_EOC_g"] == pytest.approx(N_eoc * M / float(opt.AVOGADRO), rel=1e-5)
    row = opt.run_one(opt.RunSpec(di, 2, t, 20.0, None, lines, {(42, 99, None)}, M))
    assert row["status"] == "excluded" and "Mo99" in row["note"]


@needs_lib
def test_step_decay_library_real_files():
    """Real JEFF data: every unstable state's branching ratios sum to ~1, and Mo-99
    decays to Tc-99 ground and isomer only. No values are hard-coded."""
    lib = opt.DecayLibrary(str(_paths().path))
    lam, br = lib.get((42, 99, 0))
    assert lam > 0 and {d for d, _ in br} == {(43, 99, 0), (43, 99, 1)}
    for Z in (42, 43):
        for (A, I), (lam, branches) in lib._load(Z).items():
            if lam > 0 and branches:
                assert sum(b for _, b in branches) == pytest.approx(1.0, abs=2e-3), (Z, A, I)


@needs_lib
def test_step_solver_matches_isotopia_for_unfed_products(tmp_path):
    """With one constant step, a product that nothing decays into must have exactly
    ISOTOPIA's inventory at EOI (same production, burnup and decay; float32 in
    ISOTOPIA). Checks every such product of p + Mo-100 at 20 MeV."""
    paths = _paths()
    lines = _proton_lines("Mo", 100, 20.0)
    # The step solver hits only the target: compare with ISOTOPIA's single-hit run
    st = run(lines + ["hits n"], out=io.StringIO(), outdir=str(tmp_path))
    target = (42, 100, 0)
    P, P_T = opt.production_states(st, target)
    lib = opt.DecayLibrary(paths.path)
    checked = 0
    for s in P:
        if st.Nisomer[(s[0], s[1])] != -1 or lib.get(s) is None:
            continue
        nodes = opt.build_network(target, s, set(P), lib, [])
        if nodes != [target, s]:
            continue                                   # fed by decay: ISOTOPIA's model differs
        prob = opt.StepProblem(np.array([19.0, 21.0]), np.array([[0.0, P[s]]] * 2), np.array([P_T, P_T]),
                               opt.decay_matrix(nodes, lib), float(st.N_0), float(st.Tir), 0.0, 1)
        ours = prob.evolve([20.0], [float(st.Tir)])[0][1]
        assert ours == pytest.approx(float(st.Niso[(s[0], s[1], -1)][st.Ntime]), rel=1e-4), s
        checked += 1
    assert checked >= 3


@needs_lib
def test_stable_di_mass(tmp_path):
    """Stable Ru-100 from p + Ru-101 at 30 MeV: previously rejected (no activity),
    now reported as a mass. A stable product cannot decay, so its mass cannot
    drop during cooling. Analytic check of the rate: at early times N = N_0 R t
    for direct production, so the first-step rate is N_0 R M / N_A per mA h.
    Tolerance 5%: beta+ feeding from Rh-100 adds a small second-order term."""
    paths = _paths()
    t = opt.Target(44, 101, True)
    lines = _proton_lines("Ru", 101, 30.0)
    M = opt.molar_mass(paths.path, 44, 100)
    row = opt.run_one(opt.RunSpec((44, 100, 0), 2, t, 30.0, None, lines, molar_mass=M))
    assert row["status"] == "ok" and row["m_EOI_g"] > 0
    assert row["m_EOC_g"] >= row["m_EOI_g"] * (1 - 1e-6)
    st = run(lines, out=io.StringIO(), outdir=str(tmp_path))
    key = opt.di_key(st, (44, 100, 0))
    direct = float(st.N_0) * float(st.reaction_rate[key]) * M / float(opt.AVOGADRO)   # g/s
    assert row["m_rate"] == pytest.approx(direct * 3600 / (float(st.Ibeam) * 1e3), rel=0.05)


@needs_lib
def test_beam_that_stops_in_the_target_is_flagged():
    """p + Mo-100 at 8 MeV stops well inside 0.05 cm. ISOTOPIA then irradiates only
    the depth the beam reaches, so Leff < thickness, and the row carries the note
    that main() turns into a warning."""
    paths = _paths()
    M = opt.molar_mass(paths.path, 43, 99)
    row = opt.run_one(opt.RunSpec((43, 99, 1), 2, opt.Target(42, 100, True), 8.0, None,
                                  _proton_lines("Mo", 100, 8.0), molar_mass=M))
    assert row["status"] == "ok" and row["note"].startswith(opt.BEAM_STOPS)
    assert 0 < row["Leff_cm"] < 0.05 and row["Eback_MeV"] < 8.0


# ---------------------------------------------------------------- stopping-power fallback

def test_stopping_warnings_one_per_bethe_target():
    """Only targets that ran on Bethe-Bloch are warned about, once each, in order."""
    rows = [{"projectile": "p", "target": "Np237", "stopping": "bethe"},
            {"projectile": "p", "target": "Mo100", "stopping": "srim"},
            {"projectile": "p", "target": "Np237", "stopping": "bethe"},
            {"projectile": "a", "target": "Np237", "stopping": "bethe"},
            {"projectile": "n", "target": "Mo100", "stopping": None},
            {"projectile": "p", "target": "U238", "status": "error"}]   # failed run: no model
    w = opt.stopping_warnings(rows)
    assert len(w) == 2 and w[0].startswith("p+Np237:") and w[1].startswith("a+Np237:")
    assert all("Bethe-Bloch" in x for x in w)


@needs_lib
def test_target_above_uranium_falls_back_to_bethe_bloch():
    """Np (Z = 93) has no SRIM table, so ISOTOPIA solves Eback with Bethe-Bloch. The
    run must still honour the requested thickness, record the model, and be warned
    about. Check value: Leff equals the requested 0.05 cm, as in the SRIM test above."""
    paths = _paths()
    M = opt.molar_mass(paths.path, 94, 237)
    row = opt.run_one(opt.RunSpec((94, 237, 0), 2, opt.Target(93, 237, False), 30.0, None,
                                  _proton_lines("Np", 237, 30.0), molar_mass=M))
    assert row["status"] in ("ok", "not_produced"), row["note"]
    assert row["stopping"] == "bethe"
    assert row["Leff_cm"] == pytest.approx(0.05, rel=1e-3)
    assert 0 < row["Eback_MeV"] < 30.0
    assert opt.stopping_warnings([row])[0].startswith("p+Np237:")


@needs_lib
def test_bethe_bloch_beam_that_stops_is_an_error():
    """With Bethe-Bloch a beam that would stop in the target cannot be followed (the
    formula is not valid below its maximum), so the run fails with ISOTOPIA's message
    rather than returning a silently wrong Eback. main() lists error rows under Warnings."""
    paths = _paths()
    M = opt.molar_mass(paths.path, 94, 237)
    row = opt.run_one(opt.RunSpec((94, 237, 0), 2, opt.Target(93, 237, False), 8.0, None,
                                  _proton_lines("Np", 237, 8.0), molar_mass=M))
    assert row["status"] == "error" and "Bethe-Bloch" in row["note"]


# ---------------------------------------------------------------- --crosspath (user.libs/)

def _xs(path, first_energy):
    """Made-up non-elastic table [MeV, mb] starting at first_energy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"# test values\n  {first_energy:.6e}  1.0e+02\n  3.000000e+01  1.0e+02\n")


def _library(root, nuclides):
    for name, first_energy in nuclides:
        _xs(root / "p" / name / "iaea.2026" / "tables" / "xs" / f"p-{name}-MT005.iaea.2026", first_energy)


def test_crosspath_adds_user_targets_and_reads_user_tables_first(tmp_path):
    """Targets of both libraries are candidates; a target's user table is read first."""
    default, user = tmp_path / "default", tmp_path / "user"
    _library(default, [("Mo100", 5.0)])
    _library(user, [("Mo098", 2.0), ("Mo100", 1.0)])
    path, k0, di = str(ROOT) + "/", opt.PARSYM.index("p"), (43, 99, 1)

    plain = opt.candidate_targets(di, k0, path, f"{default}/", False, [])
    both = opt.candidate_targets(di, k0, path, f"{default}/", False, [], f"{user}/")
    assert [t.name for t in plain] == ["Mo100"]
    assert sorted(t.name for t in both) == ["Mo100", "Mo98"]

    mo100 = opt.Target(42, 100, True)
    assert opt.library_emin(f"{default}/", k0, mo100) == 5.0
    assert opt.library_emin(f"{default}/", k0, mo100, f"{user}/") == 1.0


def test_crosspath_reaches_every_run_and_is_reported():
    args = opt.parse_args(["Tc99_m1", "-p", "p", "--de", "1", "--crosspath"])
    assert args.crosspath
    lines = opt.base_lines(opt.Target(42, 100, True), opt.PARSYM.index("p"), args)
    assert "crosspath y" in lines
    assert "crosspath y" not in opt.base_lines(
        opt.Target(42, 100, True), opt.PARSYM.index("p"),
        opt.parse_args(["Tc99_m1", "-p", "p", "--de", "1"]))
    used = opt.user_table_warnings([{"user_tables": ["p/b", "p/a"]}, {"user_tables": ["p/a"]}, {}])
    assert used == [("--crosspath: 2 cross-section table(s) taken from user.libs/ instead of the "
                     "default library; data from the two sources need not be consistent: p/a, p/b")]
    assert "no table in user.libs/ was used" in opt.user_table_warnings([{}])[0]


def test_crosspath_completes_natural_targets(tmp_path):
    """With --crosspath an isotope folder in user.libs/ counts for a natural target."""
    code = _abundance_files(tmp_path, {42: (98, 100)})
    default, user = tmp_path / "default", tmp_path / "user"
    _library(default, [("Mo100", 5.0)])
    _library(user, [("Mo098", 2.0)])
    assert opt.natural_targets(2, code, f"{default}/", []) == []
    (t,) = opt.natural_targets(2, code, f"{default}/", [], f"{user}/")
    assert t.name == "Mo_nat"
    (t,) = opt.natural_candidates((43, 99, 1), 2, code, f"{default}/", [], f"{user}/")
    assert t.in_window


# ---------------------------------------------------------------- memoization (run cache)

def _mo100_spec(di, cache_dir, ebeam=20.0, target=None, thickness=0.05):
    paths = _paths()
    lines = [x if not x.startswith("thickness") else f"thickness {thickness}"
             for x in _proton_lines("Mo", 100, ebeam)]
    return opt.RunSpec(di, 2, target or opt.Target(42, 100, True), ebeam, None, lines,
                       molar_mass=opt.molar_mass(paths.path, di[0], di[1]),
                       cache_dir=None if cache_dir is None else str(cache_dir))


def _no_fresh_runs(monkeypatch):
    def fail(lines):
        raise AssertionError("ISOTOPIA was run although the result is cached")
    monkeypatch.setattr(run_cache, "_fresh", fail)


@needs_lib
def test_cached_row_is_identical_to_fresh(tmp_path):
    """A cache hit must give exactly the row of a fresh run (float32 values round-trip)."""
    fresh = opt.run_one(_mo100_spec((43, 99, 1), None))
    first = opt.run_one(_mo100_spec((43, 99, 1), tmp_path))       # miss: runs and saves
    assert len(list(tmp_path.rglob("*.npz"))) == 1
    second = opt.run_one(_mo100_spec((43, 99, 1), tmp_path))      # hit
    assert fresh["status"] == "ok" and fresh == first == second


@needs_lib
def test_cache_is_reused_for_another_di(tmp_path, monkeypatch):
    """One run holds every residual, so a search for another DI on the same input
    reads the cache. Results match fresh runs for that DI."""
    opt.run_one(_mo100_spec((43, 99, 1), tmp_path))               # fills the cache (Tc-99m)
    fresh = opt.run_one(_mo100_spec((42, 99, 0), None))           # Mo-99, no cache
    _no_fresh_runs(monkeypatch)
    cached = opt.run_one(_mo100_spec((42, 99, 0), tmp_path))
    assert fresh["status"] == "ok" and cached == fresh


@needs_lib
def test_snapshot_matches_state(tmp_path):
    """Every attribute the search reads is identical between State and RunSnapshot."""
    lines = _proton_lines("Mo", 100, 20.0)
    st = run_cache.cached_run(lines, tmp_path)
    snap = run_cache.cached_run(lines, tmp_path)
    assert isinstance(snap, run_cache.RunSnapshot)
    for name in run_cache._SCALARS + ("stopping_model", "beam_stops", "run_warnings", "user_tables"):
        assert getattr(snap, name) == getattr(st, name), name
    assert np.array_equal(snap.Tgrid, st.Tgrid)
    for name in ("Niso", "activity"):
        assert set(getattr(snap, name)) == set(getattr(st, name)), name
        assert all(np.array_equal(getattr(snap, name)[k], getattr(st, name)[k]) for k in getattr(st, name))
    for name in ("reaction_rate", "rpexist", "rtyp", "Nisomer", "lam"):
        assert dict(getattr(snap, name)) == dict(getattr(st, name)), name
    assert snap.Nisomer[(1, 1)] == -1 and snap.reaction_rate[(1, 1, 5)] == 0   # State's defaults


@needs_lib
def test_cache_key_depends_on_input(tmp_path):
    """A different thickness (or any input line) is a different run."""
    opt.run_one(_mo100_spec((43, 99, 1), tmp_path, thickness=0.05))
    opt.run_one(_mo100_spec((43, 99, 1), tmp_path, thickness=0.02))
    assert len(list(tmp_path.rglob("*.npz"))) == 2
    lines = _proton_lines("Mo", 100, 20.0)
    assert run_cache.cache_key(lines) != run_cache.cache_key(lines + ["hits n"])


def test_cache_key_follows_user_tables(tmp_path, monkeypatch):
    """With crosspath y, editing a table in user.libs/ is a different run; without it,
    user.libs/ does not enter the key."""
    monkeypatch.setattr(run_cache, "user_directory", lambda: str(tmp_path))
    table = tmp_path / "p" / "Mo100" / "x.txt"
    table.parent.mkdir(parents=True)
    table.write_text("1 2\n")
    plain = ["projectile p", "element Mo", "mass 100"]
    user = plain + ["crosspath y"]
    before = run_cache.cache_key(plain), run_cache.cache_key(user)
    table.write_text("1 3\n")
    assert run_cache.cache_key(plain) == before[0]
    assert run_cache.cache_key(user) != before[1]
    assert not run_cache.reads_user_tables(user + ["crosspath n"])


@needs_lib
def test_snapshot_keeps_user_tables(tmp_path, monkeypatch):
    """A crosspath y run read from the cache reports the same user.libs/ tables as fresh."""
    import isotopia_py.inputdeck as inputdeck
    user = tmp_path / "user"
    rel = Path("p/Mo100/iaea.2026/tables/xs/p-Mo100-MT005.iaea.2026")
    (user / rel).parent.mkdir(parents=True)
    (user / rel).write_bytes((LIBS / rel).read_bytes())
    for module in (inputdeck, run_cache):
        monkeypatch.setattr(module, "user_directory", lambda: user.as_posix())
    lines = _proton_lines("Mo", 100, 20.0) + ["crosspath y"]
    fresh = run_cache.cached_run(lines, tmp_path / "cache")
    hit = run_cache.cached_run(lines, tmp_path / "cache")
    assert isinstance(hit, run_cache.RunSnapshot)
    assert list(fresh.user_tables) == [rel.as_posix()]
    assert hit.user_tables == fresh.user_tables


@needs_lib
def test_failed_run_is_cached(tmp_path, monkeypatch):
    """The same input fails the same way, so the error is cached and replayed."""
    paths = _paths()
    spec = opt.RunSpec((94, 237, 0), 2, opt.Target(93, 237, False), 8.0, None,
                       _proton_lines("Np", 237, 8.0), molar_mass=opt.molar_mass(paths.path, 94, 237),
                       cache_dir=str(tmp_path))
    first = opt.run_one(spec)
    _no_fresh_runs(monkeypatch)
    assert opt.run_one(spec) == first and first["status"] == "error"


@needs_lib
def test_corrupt_cache_file_is_rerun(tmp_path):
    lines = _proton_lines("Mo", 100, 20.0)
    run_cache.cached_run(lines, tmp_path)
    (f,) = tmp_path.rglob("*.npz")
    f.write_bytes(b"not a zip file")
    assert not isinstance(run_cache.cached_run(lines, tmp_path), run_cache.RunSnapshot)
    assert isinstance(run_cache.cached_run(lines, tmp_path), run_cache.RunSnapshot)


@needs_lib
def test_target_outside_window_is_labelled_not_ranked(tmp_path):
    """A target whose residual window misses the DI is run (cache) but labelled."""
    t = opt.Target(42, 100, True, in_window=False)
    row = opt.run_one(_mo100_spec((43, 99, 1), tmp_path, target=t))
    assert row["status"] == opt.OUTSIDE and "not a zero cross section" in row["note"]
    assert row["Leff_cm"] == pytest.approx(0.05, rel=1e-3)       # the run itself happened
    assert len(list(tmp_path.rglob("*.npz"))) == 1


def test_isotopia_warnings_parser():
    text = (" Header\n ISOTOPIA-warning: missing cross sections for 2 nuclide(s):\n"
            "   Nb97       stable\n   Zr95       5.5e+06 s\n Next block\n"
            "   indented but not a warning\n ISOTOPIA-warning: no SRIM stopping table\n")
    assert run_cache.isotopia_warnings(text) == [
        "ISOTOPIA-warning: missing cross sections for 2 nuclide(s): Nb97 stable Zr95 5.5e+06 s",
        "ISOTOPIA-warning: no SRIM stopping table"]


# ---------------------------------------------------------------- natural-abundance targets

def _abundance_files(tmp_path, entries):
    ab = tmp_path / "code" / "files" / "abundance"
    ab.mkdir(parents=True, exist_ok=True)
    for Z, masses in entries.items():
        (ab / f"z{Z:03d}").write_text("".join(f"{Z:4d}{A:4d}{50.0:11.6f}\n" for A in masses))
    return str(tmp_path / "code")


def test_natural_targets_need_every_isotope(tmp_path):
    """A natural element is run only if every isotope of its abundance file has a library
    folder; single-isotope elements are not repeated as natural targets."""
    code = _abundance_files(tmp_path, {42: (98, 100), 29: (63, 65), 79: (197,)})
    lib = tmp_path / "libs" / "p"
    for name in ("Mo098", "Mo100", "Cu063", "Au197"):
        (lib / name).mkdir(parents=True)
    warnings: list[str] = []
    targets = opt.natural_targets(2, code, str(tmp_path / "libs"), warnings)
    assert [t.name for t in targets] == ["Mo_nat"] and targets[0].natural and targets[0].A == 0
    assert any("Cu (no Cu065)" in w for w in warnings)
    assert any("single-isotope" in w and "Au" in w for w in warnings)


def test_natural_candidates_window_and_di_in_target(tmp_path):
    code = _abundance_files(tmp_path, {42: (98, 100)})
    for name in ("Mo098", "Mo100"):
        (tmp_path / "libs" / "p" / name).mkdir(parents=True)
    libs = str(tmp_path / "libs")
    (t,) = opt.natural_candidates((43, 99, 1), 2, code, libs, [])
    assert t.name == "Mo_nat" and t.in_window                 # Mo100(p,2n)Tc99m
    (t,) = opt.natural_candidates((26, 55, 0), 2, code, libs, [])
    assert not t.in_window                                    # Fe-55 is outside both windows
    warnings: list[str] = []
    assert opt.natural_candidates((42, 98, 0), 2, code, libs, warnings) == []
    assert any("DI is one of its isotopes" in w for w in warnings)
    assert opt.natural_candidates((42, 99, 0), 2, code, libs, [])   # Mo-99 is not in natural Mo


def test_natural_not_with_steps():
    with pytest.raises(SystemExit):
        opt.parse_args(["Tc99_m1", "-p", "p", "--de", "5", "--steps", "2", "--natural"])


def _run_in(folder: Path, lines: list[str]):
    """isotopia_py.run with its own output folder."""
    folder.mkdir(parents=True, exist_ok=True)
    return run(lines, out=io.StringIO(), outdir=str(folder))


NAT_MO = ["projectile p", "element Mo", "mass 0", "Ibeam 1", "Tirrad 1 d", "Tcool 1 d",
          "thickness 0.05", "Ebeam 20.000000"]


def _needs_mo_isotopes():
    libs = LIBS / "p"
    return not all((libs / f"Mo{A:03d}").is_dir() for A in (92, 94, 95, 96, 97, 98, 100))


@needs_lib
def test_natural_snapshot_holds_isotopia_natural_totals(tmp_path):
    """The cache keeps ISOTOPIA's natural totals (Nisonat, activitynat, reaction_ratenat,
    N_0_nat) under the usual names, fresh and from the cache alike."""
    if _needs_mo_isotopes():
        pytest.skip("needs every natural Mo isotope in the p library")
    st = _run_in(tmp_path / "run", NAT_MO)
    fresh = run_cache.cached_run(NAT_MO, tmp_path / "cache")
    hit = run_cache.cached_run(NAT_MO, tmp_path / "cache")
    assert (fresh.natural, fresh.from_cache, hit.from_cache) == (True, False, True)
    keys = [k for k, v in st.Ynatexist.items() if v]
    for snap in (fresh, hit):
        assert snap.N_0 == st.N_0_nat
        assert all(np.array_equal(snap.Niso[k], st.Nisonat[k]) for k in keys)
        assert all(np.array_equal(snap.activity[k], st.activitynat[k]) for k in keys)
        assert all(snap.reaction_rate[k] == st.reaction_ratenat[k] for k in keys)


@needs_lib
def test_natural_run_is_abundance_weighted_sum_of_matched_isotope_runs(tmp_path):
    """Physics check of ISOTOPIA's natural model (natural.f90, kinetics.activities):
    the natural result equals the sum over isotopes of abundance x single-isotope run,
    when each isotope run sees the natural material (density rho_nat A / M_avg, so the
    same atoms per cm3, Eback and target atoms). Agreement is float32 rounding."""
    if _needs_mo_isotopes():
        pytest.skip("needs every natural Mo isotope in the p library")
    nat = _run_in(tmp_path / "nat", NAT_MO)
    rho, M_avg = float(nat.rho_target), float(nat.molar_mass())
    abun = {int(nat.isotope[k]): nat.abun[k] for k in range(1, nat.isonum + 1)}
    iso = {A: _run_in(tmp_path / f"m{A}", [x for x in NAT_MO if x != "mass 0"]
                      + [f"mass {A}", f"rho {rho * A / M_avg!r}"]) for A in abun}
    assert {round(float(s.Eback), 5) for s in iso.values()} == {round(float(nat.Eback), 5)}
    for key, exists in nat.Ynatexist.items():
        if not exists or not np.any(nat.Nisonat[key]):
            continue
        total = np.zeros_like(nat.Nisonat[key])
        for A, ab in abun.items():                      # same order as kinetics.activities
            total[1:] += ab * iso[A].Niso[key][1:]
        assert np.allclose(total, nat.Nisonat[key], rtol=1e-5, atol=0), key


@needs_lib
def test_natural_route_row(tmp_path):
    """run_one on Mo_nat reads the natural totals: m_EOC from Nisonat of Tc-99m."""
    if _needs_mo_isotopes():
        pytest.skip("needs every natural Mo isotope in the p library")
    paths = _paths()
    M = opt.molar_mass(paths.path, 43, 99)
    row = opt.run_one(opt.RunSpec((43, 99, 1), 2, opt.Target(42, 0, True), 20.0, None, list(NAT_MO),
                                  molar_mass=M, cache_dir=str(tmp_path)))
    st = _run_in(tmp_path / "run", NAT_MO)
    assert row["status"] == "ok" and row["target"] == "Mo_nat"
    g_per_atom = M / float(opt.AVOGADRO)                      # as in opt.mass_outputs
    assert row["m_EOC_g"] == float(st.Nisonat[(43, 99, 1)][opt.eoc_index(st)]) * g_per_atom
    assert row["Eback_MeV"] == float(st.Eback)


# ---------------------------------------------------------------- energy search (--search)

def _fake_routes(monkeypatch, curves: dict, grid=range(1, 101)):
    """Specs for synthetic routes and a run_one that reads yield(E) from `curves`;
    returns (specs, list of evaluated (target, E))."""
    calls = []

    def fake_run_one(spec):
        calls.append((spec.target.name, spec.ebeam))
        v = curves[spec.target.name](spec.ebeam)
        return {"projectile": "p", "target": spec.target.name, "Ebeam_MeV": spec.ebeam,
                "m_EOC_g": v, "status": "ok" if v > 0 else "not_produced", "note": ""}

    monkeypatch.setattr(opt, "run_one", fake_run_one)
    specs = [opt.RunSpec((43, 99, 1), 2, opt.Target(Z, A, True, in_window=Z != 1), float(e), None, [])
             for Z, A, name in ((42, 100, "Mo100"), (42, 98, "Mo98"), (1, 1, "H1")) if name in curves
             for e in grid]
    return specs, calls


def _args(**kw):
    import types
    return types.SimpleNamespace(**{"search": "bracket", "coarse": 5.0, "metric": "eoc", "jobs": 1, **kw})


def _best(rows, target):
    r = max((r for r in rows if r["target"] == target), key=lambda r: opt.metric_value(r, "m_EOC_g"))
    return r["Ebeam_MeV"]


def test_bracket_finds_single_peak_with_fewer_runs(monkeypatch):
    curves = {"Mo100": lambda e: max(0.0, 1e-6 * (1 - ((e - 37) / 30) ** 2))}   # one peak at 37 MeV
    specs, calls = _fake_routes(monkeypatch, curves)
    rows = opt.search_routes(specs, _args(), [])
    assert _best(rows, "Mo100") == 37.0
    assert len(calls) == len(set(calls)) < 30                   # each energy once; vs 100 for full


def test_bracket_coarse_pass_picks_the_higher_of_two_peaks(monkeypatch):
    """Halving alone would climb the first peak (20 MeV); the 5 MeV coarse pass sees
    that the second (63 MeV) is higher and halving refines around it."""
    def two_peaks(e):
        return 1e-6 * np.exp(-((e - 20) / 6) ** 2) + 2e-6 * np.exp(-((e - 63) / 8) ** 2)
    specs, _ = _fake_routes(monkeypatch, {"Mo100": two_peaks})
    assert _best(opt.search_routes(specs, _args(), []), "Mo100") == 63.0


def test_bracket_handles_threshold_and_outside_window(monkeypatch):
    """Zero yield below a 30 MeV threshold does not stop the search; a route outside
    the residual window is listed but never run."""
    curves = {"Mo98": lambda e: 0.0 if e < 30 else 1e-7 * np.exp(-((e - 44) / 10) ** 2),
              "H1": lambda e: 0.0}
    specs, calls = _fake_routes(monkeypatch, curves)
    warnings: list[str] = []
    rows = opt.search_routes(specs, _args(), warnings)
    assert _best(rows, "Mo98") == 44.0
    assert not [c for c in calls if c[0] == "H1"]
    assert [r["status"] for r in rows if r["target"] == "H1"] == [opt.OUTSIDE]
    assert any("instead of" in w for w in warnings)


def test_full_search_evaluates_every_energy(monkeypatch):
    specs, calls = _fake_routes(monkeypatch, {"Mo100": lambda e: 1e-6})
    rows = opt.search_routes(specs, _args(search="full"), [])
    assert len(rows) == len(calls) == 100


def test_search_defaults_and_steps_use_full_grid():
    a = opt.parse_args(["Tc99_m1", "-p", "p"])
    assert (a.de, a.search, a.coarse) == (1.0, "bracket", 5.0)
    assert opt.parse_args(["Tc99_m1", "-p", "p", "--steps", "2"]).search == "full"
    with pytest.raises(SystemExit):
        opt.parse_args(["Tc99_m1", "-p", "p", "--de", "2", "--coarse", "1"])
