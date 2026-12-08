"""Figures of a run (isotopia_py.plots) and missing cross sections.

1. Missing cross sections: a target with no library and an isotope of a natural target
   with no library stop the run (MissingCrossSectionError); an xsfile that does not exist
   is a warning and the run goes on. (A layer without cross sections, also a warning:
   test_layers.py.)
2. p + Mo-100 (single hit, for speed): the mass scan saturates at the analytic value
   P / lambda for a product made directly (Tc-99m's own production and decay), the decay
   tree has both routes to Tc-99m (direct and via Mo-99), and every figure is written.
Needs isotopia.libs/ in this repository, else skipped.
"""
from __future__ import annotations

import io
import math

import numpy as np
import pytest
from fakes import LIBS, SAMPLES

from isotopia_py import plots
from isotopia_py.run import run
from isotopia_py.state import MissingCrossSectionError

needs_libs = pytest.mark.skipif(not (LIBS / "p" / "Mo100").is_dir(), reason="isotopia.libs not found")
MO100 = ["projectile p", "element Mo", "mass 100", "Ebeam 16.", "Eback 12.", "Ibeam 0.1",
         "Tirrad 6 h", "Tcool 6 h"]
TC99M, MO99 = (43, 99, 1), (42, 99, 0)


# ----------------------------------------------------------------------------
# 1. Missing cross sections
# ----------------------------------------------------------------------------

@needs_libs
@pytest.mark.parametrize("deck, message", [
    (["projectile p", "element Cu", "mass 64", "Ebeam 12.", "Eback 8."], "p-Cu064-MT005"),
    (["projectile p", "element Ta", "mass 0", "Ebeam 12.", "Eback 8."], "p-Ta180-MT005"),
], ids=["target", "natural-isotope"])
def test_missing_target_cross_section_stops_the_run(deck, message, tmp_path):
    if "Ta" in deck[1] and (LIBS / "p" / "Ta180").is_dir():
        pytest.skip("the library has p + Ta-180")
    with pytest.raises(MissingCrossSectionError, match=message):
        run(deck + ["hits n"], out=io.StringIO(), outdir=str(tmp_path))


@needs_libs
def test_missing_xsfile_is_a_warning(tmp_path):
    out = io.StringIO()
    st = run(MO100 + ["xsfile 43 99 does_not_exist.txt", "hits n"], out=out,
             outdir=str(tmp_path))
    assert any("xsfile does not exist: does_not_exist.txt" in m for m in st.missing_xs)
    assert "ISOTOPIA-warning:" in out.getvalue() and "does_not_exist.txt" in out.getvalue()
    assert (tmp_path / "Mo099.act").is_file()   # the run went on; the other products are there


# ----------------------------------------------------------------------------
# 2. Figures
# ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mo100(tmp_path_factory):
    if not (LIBS / "p" / "Mo100").is_dir() or not SAMPLES.is_dir():
        pytest.skip("isotopia.libs or isotopia/ not found")
    out = tmp_path_factory.mktemp("mo100")
    st = run(MO100 + ["hits n"], out=io.StringIO(), outdir=str(out))
    return st, plots.network(st), out


def test_mass_scan_peaks_where_burnup_overtakes(mo100):
    st, net, _ = mo100
    res = plots.optimal_irradiation(st, MO99, net=net)
    # Mo-99 is made only directly: N(t) = N0 R/(lambda - R_T) (e^{-R_T t} - e^{-lambda t}).
    # It peaks at t_peak = ln(lambda/R_T)/(lambda - R_T): past it, the burnt-up target makes
    # less than decays, a net loss
    lam, R_T = net.library.get(MO99).lam, net.irr.burnup
    P = net.irr.N0 * net.irr.rates[MO99]
    mass = plots.molar_mass(st, 42, 99) / 6.02214076e23
    t = res["times"]
    exact = P / (lam - R_T) * (np.exp(-R_T * t) - np.exp(-lam * t)) * mass
    np.testing.assert_allclose(res["grams"], exact, rtol=1e-6, atol=exact.max() * 1e-12)
    t_peak = math.log(lam / R_T) / (lam - R_T)
    assert res["t_peak_estimate"] == pytest.approx(t_peak, rel=1e-9)
    assert t[-1] > t_peak                               # the default scan reaches the peak
    assert res["net_loss"] and res["t_peak"] == pytest.approx(t_peak, abs=2 * (t[1] - t[0]))
    # 99 % of the peak mass: first grid time where the exact curve is there
    m_peak = P / (lam - R_T) * (np.exp(-R_T * t_peak) - np.exp(-lam * t_peak)) * mass
    t_99 = t[np.argmax(exact >= 0.99 * exact.max())]
    assert res["m_peak"] == pytest.approx(m_peak, rel=1e-6) and res["t_99"] == t_99
    assert res["m_run"] == pytest.approx(np.interp(float(st.Tir), t, exact), rel=1e-6)


def test_decay_tree_has_both_routes_to_tc99m(mo100):
    st, net, _ = mo100
    tree = plots.decay_tree(st, TC99M, net=net)
    pairs = {(a, b, kind) for a, b, kind, *_ in tree["edges"]}
    target = (42, 100, 0)
    assert (target, TC99M, "beam") in pairs            # Mo-100(p,2n)Tc-99m
    assert (target, MO99, "beam") in pairs             # Mo-100(p,pn)Mo-99
    assert (MO99, TC99M, "decay") in pairs             # Mo-99 -> Tc-99m (b-)
    assert (43, 99, 0) in tree["downstream"]           # Tc-99m -> Tc-99 (IT)
    # Tc-99 lives 2e5 y (> 1 day): treated as stable, so its own decay is not drawn
    assert not any(a == (43, 99, 0) and kind == "decay" for a, b, kind, *_ in tree["edges"])
    assert (TC99M, (44, 99, 0), "decay") in pairs      # Tc-99m -> Ru-99 (b-) still is
    labels = {text for a, b, kind, value, text in tree["edges"] if (a, b) == (target, TC99M)}
    assert labels == {"(p,2n)"}
    decay_labels = {(a, b): text for a, b, kind, value, text in tree["edges"] if kind == "decay"}
    assert decay_labels[(MO99, TC99M)] == "β⁻" and decay_labels[(TC99M, (43, 99, 0))] == "IT"
    # Total hazard (radiological + chemical) from the team index: Tc-99m (3.4) and Mo-99 (5.2)
    # are below High (6.5), so they are not outlined
    from isotopia_py import hazard
    assert tree["hazard"][TC99M] == pytest.approx(hazard.nuclide(43, 99, 1).product_score)
    assert plots._hot(tree["hazard"][TC99M]) is None and plots._hot(tree["hazard"][MO99]) is None
    assert tree["radioactive"][MO99] and not tree["radioactive"][(44, 99, 0)]   # Ru-99 is stable


def test_outline_uses_total_hazard_so_stable_reactive_nuclides_count():
    """A stable nuclide of a violently reactive element (Cs-133: R = 0, C = 10) is outlined
    Severe from its total score; its radiological score alone would leave it unmarked."""
    from isotopia_py import hazard
    cs = (55, 133, 0)
    assert plots._hazard_score(cs) == pytest.approx(hazard.nuclide(*cs).product_score) == pytest.approx(10.0)
    assert plots._hot(plots._hazard_score(cs))[0] == "Severe" and not plots._radioactive(cs)


def test_scaled_tree_and_gif(mo100):
    from PIL import Image
    st, net, out = mo100
    # Font (and with it the box, all of one rounded shape) grows with log(atoms), from the
    # smallest at SCALE_DECADES below the largest product (or none) to the largest
    lo, hi = plots.SCALE_FONT
    assert plots._scale_font(0.0, 1e15) == lo and plots._scale_font(1e15, 1e15) == pytest.approx(hi)
    assert plots._scale_font(1e15 * 10 ** -plots.SCALE_DECADES / 10, 1e15) == pytest.approx(lo)
    assert lo < plots._scale_font(1e12, 1e15) < plots._scale_font(1e14, 1e15) < hi
    t_irr, t_cool = float(st.Tir), float(st.Tco)
    tree = plots.plot_decay_tree(st, TC99M, str(out / "scaled.png"), net=net, at_time=t_irr)
    inv = plots.inventory(net, [t_irr])
    assert tree["atoms"][MO99] == pytest.approx(float(inv[MO99][0]), rel=1e-12)
    gif = plots.animate_decay_tree(st, TC99M, str(out / "tree.gif"), net=net)
    assert gif["times"] == pytest.approx([0.05 * t_irr, 0.5 * t_irr, t_irr,
                                          t_irr + 0.5 * t_cool, t_irr + t_cool])
    im = Image.open(out / "tree.gif")
    assert getattr(im, "n_frames", 1) == 5
    # Mo-99 and Tc-99m grow while the beam is on and fall during cooling
    a = gif["atoms"]
    assert a[0][MO99] < a[1][MO99] < a[2][MO99] and a[4][MO99] < a[3][MO99] < a[2][MO99]
    assert a[4][TC99M] < a[2][TC99M]
    # The mass panel is the DI's grams over the whole run
    t, g = gif["grams"]
    assert t[-1] == pytest.approx(t_irr + t_cool) and g[np.searchsorted(t, t_irr)] == pytest.approx(g.max())


def test_symbols_and_hazard_classes():
    assert plots._decay_symbol("b-") == "β⁻" and plots._decay_symbol("ec/b+") == "EC/β⁺"
    assert plots._decay_symbol("a") == "α" and plots._decay_symbol("b-,n") == "β⁻,n"
    assert plots._hot(6.4) is None and plots._hot(None) is None
    assert plots._hot(6.5)[0] == "High" and plots._hot(8.24)[0] == "Very high"
    assert plots._hot(9.14)[0] == "Severe"


def test_every_figure_is_written(mo100):
    st, net, out = mo100
    for name, call in [
        ("mass.png", lambda p: plots.plot_mass_vs_irradiation_time(st, TC99M, p, net=net)),
        ("activity.png", lambda p: plots.plot_activity(st, TC99M, p, net=net)),
        ("layers.png", lambda p: plots.plot_layers(st, p)),
        ("tree.png", lambda p: plots.plot_decay_tree(st, TC99M, p, net=net)),
    ]:
        path = out / name
        call(str(path))
        assert path.stat().st_size > 10_000


def test_activity_is_lambda_n(mo100):
    st, net, out = mo100
    res = plots.plot_activity(st, TC99M, str(out / "activity.png"), net=net)
    inv = plots.inventory(net, res["times"])
    np.testing.assert_allclose(res["di"], net.library.get(TC99M).lam * inv[TC99M], rtol=1e-12)
    assert res["eoi_total_Bq"] >= res["eoi_di_Bq"] > 0


def test_natural_target_is_refused(tmp_path):
    from isotopia_py.state import State
    st = State(out=io.StringIO())
    st.flagnatural = True
    with pytest.raises(ValueError, match="single-isotope"):
        plots.network(st)
