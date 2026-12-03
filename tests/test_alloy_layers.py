"""Alloy layers: 'layer <n> SS316 <thickness> [density]' (srim_tables/alloys.csv).

1. Input: alloy names in any case, the density from alloys.csv unless one is given, unknown
   names rejected, and an assumption flagged in alloys.csv repeated in the output.
2. Energy loss: the alloy's own SRIM table at its density and mean mass per atom.
3. Production on a made-up library of Fe and Ni (test values, not nuclear data; runs without
   isotopia.libs): one run per element, elements without data warned and left out, every
   element run slowed down by the alloy, and the layer's products summed over the elements.
4. The same with the real library (skipped without isotopia.libs).
"""
from __future__ import annotations

import importlib
import io
from pathlib import Path

import pytest

from isotopia_py import inputdeck, output, srim
from isotopia_py.energyloss import RangeTable
from isotopia_py.inputdeck import checkvalue, data_directories, read_keywords, readinput
from isotopia_py.run import reacinitial, run
from isotopia_py.state import IsotopiaError, State

run_module = importlib.import_module("isotopia_py.run")
REPO, LIBS = (Path(d) for d in data_directories())
ALLOYS = srim.alloy_inputs()
MO100 = ("projectile p", "element Mo", "mass 100")
CO56 = (27, 56, -1)


def _setup(*lines):
    """Read and check the input, then follow the beam through the stack (no library needed)."""
    st = State(out=io.StringIO())
    readinput(st, list(lines))
    read_keywords(st)
    checkvalue(st)
    reacinitial(st)
    return st


def _alloy_table(particle, alloy, rho=None):
    """Independent RangeTable of an alloy at its alloys.csv density and mean mass."""
    a = ALLOYS[alloy]
    return RangeTable.from_srim(srim.load_alloy_table(particle, alloy),
                                float(a["density_g_cm3"]) if rho is None else rho,
                                float(a["mean_mass_u"]))


# ---------------------------------------------------------------- 1 and 2: input, energy loss

def test_alloy_layer_slows_the_beam_with_its_own_table():
    st = _setup(*MO100, "Ebeam 18.", "layer 1 SS316 0.0254", "layer 2 target", "thickness 0.02")
    (layer,) = st.layers
    expected = float(_alloy_table("p", "SS316").exit_energy(18.0, 0.0254))
    assert (layer.alloy, layer.Z, layer.material) == ("SS316", 0, "SS316")
    assert layer.rho == float(ALLOYS["SS316"]["density_g_cm3"])
    assert layer.mass == float(ALLOYS["SS316"]["mean_mass_u"])
    assert layer.E_out == pytest.approx(expected, rel=1e-12)
    assert float(st.Ebeam) == pytest.approx(expected, rel=1e-6)


def test_alloy_name_in_any_case_and_density_given():
    st = _setup(*MO100, "Ebeam 18.", "layer 1 target", "thickness 0.02", "layer 2 ss316l 0.01 7.9")
    (layer,) = st.layers
    assert (layer.alloy, layer.rho) == ("SS316L", 7.9)
    E_in = float(st.Eback)
    assert layer.E_out == pytest.approx(
        float(_alloy_table("p", "SS316L", 7.9).exit_energy(E_in, 0.01)), rel=1e-12)


def test_alpha_beam_uses_the_alpha_table():
    st = _setup("projectile a", "element Bi", "mass 209", "Ebeam 40.", "layer 1 SS316 0.002",
                "layer 2 target", "thickness 0.002")
    (layer,) = st.layers
    assert layer.E_out == pytest.approx(
        float(_alloy_table("a", "SS316").exit_energy(40.0, 0.002)), rel=1e-12)


def test_alloy_flag_is_repeated_in_the_output(monkeypatch):
    """The 'flag' column of alloys.csv (an assumption about the composition) is a warning."""
    lines = (*MO100, "Ebeam 18.", "layer 1 SS316 0.01", "layer 2 target", "thickness 0.02")
    assert "ISOTOPIA-warning" not in _setup(*lines).out.getvalue()      # no flag in the data
    flagged = {name: dict(a) for name, a in ALLOYS.items()}
    flagged["SS316"]["flag"] = "test assumption"
    monkeypatch.setattr(srim, "alloy_inputs", lambda table_dir=None: flagged)
    assert "ISOTOPIA-warning: layer 1 (SS316): test assumption" in _setup(*lines).out.getvalue()


def test_stack_table_names_the_alloy():
    st = _setup(*MO100, "Ebeam 18.", "Ibeam 0.15", "layer 1 SS316 0.0254", "layer 2 target",
                "thickness 0.02")
    st.Ibeam, st.targetnuclide = 1.5e-4, "Mo100"
    st.out = io.StringIO()
    output._layers_out(st)
    rows = [ln.split() for ln in st.out.getvalue().splitlines() if ln[:6].strip().isdigit()]
    assert [(r[0], r[1]) for r in rows] == [("1", "SS316"), ("2", "Mo100")]


def test_layer_figure_names_the_alloy(tmp_path):
    pytest.importorskip("matplotlib")
    from isotopia_py import plots
    st = _setup(*MO100, "Ebeam 18.", "layer 1 SS316 0.0254", "layer 2 target", "thickness 0.02")
    stack = plots.plot_layers(st, str(tmp_path / "layers.png"))
    assert [s["name"] for s in stack] == ["SS316", "Mo-100"]
    assert (tmp_path / "layers.png").is_file()


def test_unknown_alloy_is_an_error():
    with pytest.raises(IsotopiaError, match="layer 1: wrong element or alloy"):
        _setup(*MO100, "Ebeam 18.", "layer 1 SS999 0.01", "layer 2 target")


# ---------------------------------------------------------------- 3. production, made-up data

def _table(path: Path, xs):
    """Made-up table: the same cross section [mb] from 1 to 30 MeV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# test values\n" + "".join(f"  {e:.6e}  {xs:.6e}\n"
                                                for e in (1.0, 5.0, 10.0, 15.0, 20.0, 30.0)))


@pytest.fixture
def library(tmp_path, monkeypatch):
    """Made-up default library: Mo100 (target), and Fe and Ni, whose isotopes all make Co56.

    Isotopes are those of files/abundance; Co56: 100 mb from Fe, 50 mb from Ni (flat).
    """
    lib = tmp_path / "lib"
    _table(lib / "p/Mo100/iaea.2026/tables/xs/p-Mo100-MT005.iaea.2026", 1000.0)
    _table(lib / "p/Mo100/iaea.2026/tables/residual/p-Mo100-rp043100.iaea.2026", 200.0)
    for z, symbol, co56 in ((26, "Fe", 100.0), (28, "Ni", 50.0)):
        for line in (REPO / "files" / "abundance" / f"z{z:03d}").read_text().splitlines():
            nuclide = f"{symbol}{int(line.split()[1]):03d}"
            base = lib / "p" / nuclide / "iaea.2026" / "tables"
            _table(base / "xs" / f"p-{nuclide}-MT005.iaea.2026", 1000.0)
            _table(base / "residual" / f"p-{nuclide}-rp027056.iaea.2026", co56)
    monkeypatch.setattr(inputdeck, "data_directories", lambda: (str(REPO), str(lib)))
    captured = {}
    summary = output.layer_production_out

    def capture(st, results):
        captured["results"] = results
        summary(st, results)

    monkeypatch.setattr(output, "layer_production_out", capture)
    return captured


def _activity(sub, key):
    """Activity [Bq] of a product at the end of irradiation in a finished natural run."""
    return float(sub.activitynat[key][sub.Ntime])


def test_alloy_layer_is_run_element_by_element(library, tmp_path):
    out = io.StringIO()
    (tmp_path / "run").mkdir()
    st = run([*MO100, "Ebeam 20.", "Eback 12.", "layer 1 SS316 0.005", "layer 2 target"],
             out=out, outdir=str(tmp_path / "run"))
    ((layer, folder, runs),) = library["results"]
    assert folder == "layer1_SS316"
    elements = [e["symbol"] for e in ALLOYS["SS316"]["elements"]]
    assert [r[0] for r in runs] == elements
    assert [r[1] for r in runs] == [float(e["weight_fraction"]) for e in ALLOYS["SS316"]["elements"]]
    done = {element: sub for element, _, sub, _ in runs if sub is not None}
    assert set(done) == {"Fe", "Ni"}
    for element in elements:
        assert (tmp_path / "run" / folder / element / "isotopia.out").is_file()
    text = out.getvalue()
    assert "no production calculated for C in layer 1 (SS316)" in text
    assert "The products below leave out C, Si, P, S, Cr, Mn, Mo." in text

    # Each element run: its share of the density, slowed down by the alloy over the layer
    for element, share, sub, _ in runs:
        if sub is None:
            continue
        assert float(sub.rho_target) == pytest.approx(share * layer.rho, rel=1e-6)
        assert float(sub.Leff) == pytest.approx(layer.thickness, rel=1e-5)
        assert (float(sub.Ebeam), float(sub.Eback)) == pytest.approx((layer.E_in, layer.E_out), rel=1e-6)
        assert "medium            SS316" in (tmp_path / "run" / folder / element / "isotopia.out").read_text()

    # The layer's products: summed over the elements
    summed = {key: act for key, act, _ in output._summed_products(list(done.values()))}
    assert summed[CO56] == pytest.approx(_activity(done["Fe"], CO56) + _activity(done["Ni"], CO56),
                                         rel=1e-12)
    (line,) = [ln for ln in text.splitlines() if ln.startswith("   Co  56")]
    assert float(line.split()[2]) == pytest.approx(summed[CO56] * float(st.rfac), rel=1e-6)


def test_element_in_alloy_differs_from_pure_element_only_by_path_length(library, tmp_path):
    """Same atoms per cm3, same energies, flat cross section: the production per atom is the
    same, so the activity scales with the path length over which the beam slows down, which
    is the alloy's in the alloy (the layer thickness) and the element's own otherwise."""
    (tmp_path / "alloy").mkdir()
    run([*MO100, "Ebeam 20.", "Eback 12.", "layer 1 SS316 0.005", "layer 2 target"],
        out=io.StringIO(), outdir=str(tmp_path / "alloy"))
    layer, _, runs = library["results"][0]
    fe = next(sub for element, _, sub, _ in runs if element == "Fe")
    (tmp_path / "pure").mkdir()
    pure = run(["projectile p", "element Fe", "mass 0", f"Ebeam {layer.E_in!r}",
                f"Eback {layer.E_out!r}", f"rho {float(fe.rho_target)!r}", "stopping srim"],
               out=io.StringIO(), outdir=str(tmp_path / "pure"))
    assert float(pure.Leff) > 1.3 * float(fe.Leff)      # Fe alone at 5.2 g/cm3 stops slower
    assert _activity(fe, CO56) / _activity(pure, CO56) == pytest.approx(
        float(fe.Leff) / float(pure.Leff), rel=1e-5)


# ---------------------------------------------------------------- 4. the real library

@pytest.mark.skipif(not (LIBS / "p" / "Fe056").is_dir(), reason="needs isotopia.libs/p in this repository")
def test_ss316_capsule_with_the_real_library(monkeypatch, tmp_path):
    captured = {}
    summary = output.layer_production_out
    monkeypatch.setattr(output, "layer_production_out",
                        lambda st, results: (captured.update(results=results), summary(st, results)))
    run([*MO100, "Ebeam 18.", "layer 1 SS316 0.005", "layer 2 target", "thickness 0.02", "hits n"],
        out=io.StringIO(), outdir=str(tmp_path))
    ((layer, _, runs),) = captured["results"]
    done = [sub for _, _, sub, _ in runs if sub is not None]
    assert done
    for sub in done:
        assert float(sub.Leff) == pytest.approx(layer.thickness, rel=1e-5)
    summed = {key: act for key, act, _ in output._summed_products(done)}
    for key, act in summed.items():
        assert act == pytest.approx(sum(a for sub in done for k, a, _ in output.layer_products(sub)
                                        if k == key or (k[:2] == key[:2] and key[2] == -1)), rel=1e-9)
